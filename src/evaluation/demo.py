# Owner: FOTSING TANKOU DAN KATEL (M4b)
"""Helpers for the oral demo (notebooks/06_demo.ipynb): score a few test-year people with the
FINAL CatBoost and show the SHAP factors that push each score up.

Nothing here tunes or selects anything:
  - settings come from results/m4_catboost_best_params.json (chosen on training years, M4a);
  - the threshold comes from results/m4_final_plan.json (frozen before the test pass);
  - the model is fitted on the training years 2019-2023 only.

This file lives in src/evaluation/ on purpose: the frozen-test guard (src/models/m4_common.fingerprint)
hashes src/models/ and src/features/, so adding a file there would invalidate Song's cached test pass.
"""
import json

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from src.config import RANDOM_STATE, RESULTS_DIR
from src.features.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.models.catboost_model import catboost_pipeline
from src.models.m4_common import CACHE

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Official ONISR code meanings ("Description des bases de donnees annuelles des accidents corporels").
# Only the columns that are likely to appear in a person's top factors are translated; any other
# code is shown as "code X", never guessed.
CODES = {
    "catu": {"1": "driver", "2": "passenger", "3": "pedestrian"},
    "sexe": {"1": "male", "2": "female"},
    "agg": {"1": "outside built-up area", "2": "inside built-up area"},
    "lum": {"1": "daylight", "2": "dusk or dawn", "3": "night, no street lights",
            "4": "night, street lights off", "5": "night, street lights on"},
    "catr": {"1": "motorway", "2": "national road", "3": "departmental road", "4": "municipal road",
             "5": "off public network", "6": "public car park", "7": "urban metropolis road", "9": "other road"},
    "secu1": {"0": "no equipment", "1": "belt", "2": "helmet", "3": "child seat", "4": "reflective vest",
              "5": "airbag (2/3 wheels)", "6": "gloves", "7": "gloves + airbag", "8": "undeterminable",
              "9": "other"},
    "obs": {"0": "no fixed obstacle", "1": "parked vehicle", "2": "tree", "3": "metal guard rail",
            "4": "concrete guard rail", "5": "other guard rail", "6": "building, wall or bridge pier",
            "7": "sign post or emergency phone", "8": "pole", "9": "street furniture", "10": "parapet",
            "11": "traffic island or bollard", "12": "kerb", "13": "ditch, embankment or rock face",
            "14": "other obstacle on the road", "15": "other obstacle on pavement or shoulder",
            "16": "left the road, no obstacle", "17": "culvert head"},
    "obsm": {"0": "no moving obstacle", "1": "pedestrian", "2": "vehicle", "4": "rail vehicle",
             "5": "domestic animal", "6": "wild animal", "9": "other"},
    "col": {"1": "2 vehicles, frontal", "2": "2 vehicles, rear-end", "3": "2 vehicles, side",
            "4": "3+ vehicles, chain", "5": "3+ vehicles, multiple", "6": "other collision", "7": "no collision"},
    "choc": {"0": "no impact", "1": "front", "2": "front right", "3": "front left", "4": "rear",
             "5": "rear right", "6": "rear left", "7": "right side", "8": "left side", "9": "multiple (rollover)"},
    "int": {"1": "not at an intersection", "2": "X intersection", "3": "T intersection", "4": "Y intersection",
            "5": "intersection with 5+ branches", "6": "roundabout", "7": "square", "8": "level crossing",
            "9": "other intersection"},
    "plan": {"1": "straight road", "2": "left curve", "3": "right curve", "4": "S-bend"},
    "surf": {"1": "normal surface", "2": "wet", "3": "puddles", "4": "flooded", "5": "snow", "6": "mud",
             "7": "ice", "8": "oil or grease", "9": "other surface"},
    "atm": {"1": "normal weather", "2": "light rain", "3": "heavy rain", "4": "snow or hail", "5": "fog or smoke",
            "6": "strong wind", "7": "dazzling sun", "8": "overcast", "9": "other weather"},
    "situ": {"0": "none", "1": "on the carriageway", "2": "on the hard shoulder", "3": "on the verge",
             "4": "on the pavement", "5": "on a cycle track", "6": "on another special lane", "8": "other"},
    "vosp": {"0": "none", "1": "cycle track", "2": "cycle lane", "3": "reserved lane"},
    "mois": {"1": "January", "2": "February", "3": "March", "4": "April", "5": "May", "6": "June", "7": "July",
             "8": "August", "9": "September", "10": "October", "11": "November", "12": "December"},
    "circ": {"1": "one-way", "2": "two-way", "3": "dual carriageway", "4": "variable lanes"},
    "locp": {"0": "not a pedestrian", "1": "on road, >50 m from a crossing", "2": "on road, <50 m from a crossing",
             "3": "on a crossing without lights", "4": "on a crossing with lights", "5": "on the pavement",
             "6": "on the verge", "7": "on a refuge or hard shoulder", "8": "on a service road", "9": "unknown"},
    "trajet": {"0": "not given", "1": "home-work", "2": "home-school", "3": "shopping", "4": "professional use",
               "5": "leisure", "9": "other"},
    "manv": {"1": "going straight", "2": "same direction, same lane", "3": "between 2 lanes", "4": "reversing",
             "5": "wrong way", "6": "crossing the central reservation", "7": "in bus lane, same direction",
             "8": "in bus lane, opposite direction", "9": "merging", "10": "U-turn",
             "11": "changing lane to the left", "12": "changing lane to the right", "13": "drifting left",
             "14": "drifting right", "15": "turning left", "16": "turning right", "17": "overtaking on the left",
             "18": "overtaking on the right", "19": "crossing the road", "21": "avoiding manoeuvre",
             "20": "parking manoeuvre", "22": "opening a door", "23": "stopped",
             "24": "parked with occupants", "25": "riding on the pavement", "26": "other manoeuvre"},
}

NAMES = {
    "age": "age", "hour": "hour", "weekend": "weekend", "night": "night (22h-6h)",
    "belt_or_helmet_recorded": "belt or helmet recorded", "equipment_none": "no equipment recorded",
    "is_overseas": "overseas department", "nbv": "number of lanes", "vma": "speed limit",
    "place": "seat position", "catu": "user category", "sexe": "sex", "trajet": "trip purpose",
    "secu1": "safety equipment", "secu2": "2nd safety equipment", "locp": "pedestrian location",
    "actp": "pedestrian action", "etatp": "pedestrian alone/group", "mois": "month", "weekday": "weekday",
    "lum": "light", "dep": "department", "agg": "area", "int": "intersection", "atm": "weather",
    "col": "collision type", "catr": "road category", "circ": "traffic regime", "vosp": "reserved lane",
    "prof": "slope", "plan": "road shape", "surf": "surface", "infra": "infrastructure",
    "situ": "accident location", "senc": "direction", "obs": "fixed obstacle hit",
    "obsm": "moving obstacle hit", "choc": "impact point", "manv": "manoeuvre", "motor": "engine",
    "road_user": "road user",
}


def frozen_choices():
    """Threshold from the frozen plan and settings from the training-year search. Read only."""
    plan = json.loads((RESULTS_DIR / "m4_final_plan.json").read_text())["plan"]
    params = json.loads((RESULTS_DIR / "m4_catboost_best_params.json").read_text())
    params.pop("cat_features", None)  # catboost_pipeline sets the tuple itself (AI_AUDIT A7)
    return plan, params, plan["thresholds"]["CatBoost"]


def final_model(X, y, params):
    """Final CatBoost fitted on all training years with the frozen settings, cached in data/m4/.

    Same recipe as src/evaluation/final_evaluation.py: clone of the selected pipeline, fit(X, y).
    The cache is reused only if settings and training rows are identical.
    """
    path = CACHE / "demo_final_catboost.joblib"
    signature = joblib.hash((params, X.index.to_numpy(), np.asarray(y)))
    if path.exists():
        saved = joblib.load(path)
        if saved["signature"] == signature:
            print("Final CatBoost loaded from data/m4/demo_final_catboost.joblib")
            return saved["model"]
    print(f"Fitting the final CatBoost on {len(X):,} training people (2019-2023), frozen settings...")
    model = catboost_pipeline(**params).fit(X, y)
    joblib.dump({"signature": signature, "model": model}, path)
    return model


def songs_cached_scores():
    """CatBoost test probabilities saved by the one frozen test pass (Song's laptop), if present."""
    path = CACHE / "final_predictions.joblib"
    if not path.exists():
        return None
    return joblib.load(path)["predictions"]["CatBoost"]


def pick_people(test_frame, road_users, seed=RANDOM_STATE):
    """One person per road-user type, drawn at random with the project seed.

    The rule is fixed before any score is seen and never looks at the outcome or the score,
    so the examples are not cherry-picked.
    """
    rows = [test_frame[test_frame["road_user"] == user].sample(1, random_state=seed) for user in road_users]
    return pd.concat(rows)


def readable(feature, value):
    """'speed limit = 80 km/h', 'fixed obstacle hit = tree', 'department = 62', ..."""
    name = NAMES.get(feature, feature)
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "__MISSING__":
        return f"{name} = missing"
    if feature == "vma":
        return f"{name} = {value:.0f} km/h"
    if feature in ("age", "hour", "nbv"):
        return f"{name} = {value:.0f}"
    if feature in ("weekend", "night", "belt_or_helmet_recorded", "equipment_none", "is_overseas"):
        return f"{name} = {'yes' if value == 1 else 'no'}"
    if feature in CODES:
        return f"{name} = {CODES[feature].get(str(value), f'code {value}')}"
    return f"{name} = {value}"


def profile(row):
    """One-line description of a person, for the oral.

    Columns are read with row["..."], never row.<name>: row.agg is the pandas method Series.agg,
    not the 'agg' column (AI_AUDIT A13).
    """
    age = "age ?" if pd.isna(row["age"]) else f"{row['age']:.0f} years"
    speed = "speed limit ?" if pd.isna(row["vma"]) else f"{row['vma']:.0f} km/h road"
    parts = [str(row["road_user"]), CODES["catu"].get(str(row["catu"]), "?"), age, speed,
             CODES["agg"].get(str(row["agg"]), "?"), CODES["lum"].get(str(row["lum"]), "?"),
             CODES["obs"].get(str(row["obs"]), f"obstacle code {row['obs']}")]
    return ", ".join(parts)


def shap_values(model, X):
    """Exact tree SHAP from CatBoost (log-odds), one column per input feature."""
    frame = model.named_steps["prep"].transform(X)
    sv = model.named_steps["model"].get_feature_importance(
        Pool(frame, cat_features=CATEGORICAL_FEATURES), type="ShapValues")
    return pd.DataFrame(sv[:, :-1], columns=FEATURES, index=X.index), sv[:, -1], frame


def top_factors(model, X, k=3):
    """The k features that push each person's score UP the most (largest positive SHAP)."""
    shap_df, _, frame = shap_values(model, X)
    rows = []
    for idx in X.index:
        best = shap_df.loc[idx].sort_values(ascending=False).head(k)
        for rank, (feature, value) in enumerate(best.items(), start=1):
            raw = X.loc[idx, feature] if feature in NUMERIC_FEATURES else frame.loc[idx, feature]
            rows.append({"person": idx, "rank": rank, "feature": feature,
                         "factor": readable(feature, raw), "shap_log_odds": round(float(value), 3)})
    return pd.DataFrame(rows)
