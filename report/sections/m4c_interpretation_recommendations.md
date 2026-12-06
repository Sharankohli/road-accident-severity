<!-- Owner: FOTSING TANKOU DAN KATEL (M4b). Report section. Sources: results/catboost_check_permutation_importance.csv,
     results/catboost_check_shap_importance.csv, results/catboost_check_high_risk_situations.csv,
     notebooks/05c_catboost_independent_check.ipynb (sections 5-6), notebooks/01_data_audit_eda.ipynb (section 8),
     notebooks/06_demo.ipynb. No new model was trained or tuned for this section. -->

# Interpretation and recommendations

> **Associations, not causes.** Everything below comes from observational records of injury accidents. A factor "associated with" a higher KSI rate is not proven to cause it. The open data also has no information on the speed actually driven, alcohol or drugs, so the model cannot see behaviour.

## Which circumstances go with severe outcomes?

Both methods use the check model fitted on folds 2–5. They are measured on **29,997 people from 13,303 fold-1 accidents that this model never saw**. Measured on its training rows, importance would show what the model memorised, not what generalises.

- **Permutation importance**: the PR-AUC lost when one column is shuffled (5 repeats).
- **SHAP values**: CatBoost's exact tree SHAP, the contribution of each column to each person's score in log-odds. Positive values push the risk up.

| Rank | Permutation (PR-AUC drop) | SHAP (mean absolute value) |
|---|---|---|
| 1 | department `dep` (0.096) | safety equipment `secu1` (0.42) |
| 2 | road user (0.083) | road user (0.37) |
| 3 | safety equipment `secu1` (0.068) | department `dep` (0.37) |
| 4 | moving obstacle hit `obsm` (0.037) | pedestrian location `locp` (0.22) |
| 5 | age (0.037) | collision type `col` (0.20) |
| 6 | fixed obstacle hit `obs` (0.026) | age (0.19) |

Figures: `report/figures/m4c_catboost_permutation_importance.png`, `report/figures/m4c_catboost_shap_summary.png`.

**What the two methods agree on** (a finding is robust when both show it):

- **Road user.** Unprotected users have the highest SHAP values: motorcyclists (+0.72; 36.7% KSI on the unseen people), cyclists, pedestrians and moped riders (+0.53 to +0.60). Bus, heavy-goods-vehicle and van occupants are strongly protected (−0.39 to −0.66).
- **Safety equipment** mostly says *who* the person is. "Helmet" (+0.68) means a two-wheeler and "belt" (−0.34) means a car occupant. It must not be read as "helmets are dangerous".
- **Obstacles and collision type.** Single-vehicle crashes (no collision, no moving obstacle) and frontal collisions raise the risk. Rear-end and chain collisions lower it. Hitting a **tree** is among the most severe events (56% KSI in the EDA).
- **Age and speed limit** raise the risk steadily: older people and higher speed limits push the score up.
- **Department** ranks at the top, but it partly stands for rural vs urban roads, and possibly for how hospital stays are recorded locally. We report it as something to investigate, not as a lever for action.
- **Time of day matters little once the place is known.** `night`, `lum` and `hour` each cost less than 0.003 PR-AUC when shuffled. Night crashes are more severe in the raw data (28.9% KSI on unlit roads vs 13.9% on lit ones), but most of that is explained by *where* they happen: unlit means rural.

## The 10 situations with the highest KSI risk

Situation = road user × speed limit × fixed obstacle hit, on the training years 2019–2023. Only situations with at least 300 people are kept (94 situations, 611,088 people). They are ranked by the out-of-fold predicted KSI rate: each person is scored by a model that never saw their accident. The observed rate comes from the data alone, with a 95% Wilson interval. The average KSI rate is 18%.

| # | Road user | Speed limit | Fixed obstacle hit | People | Observed KSI rate (95% CI) | Predicted |
|---|---|---|---|---:|---|---:|
| 1 | Motorcycle >50cc | 80 km/h | obstacle other than a tree | 2,375 | **78%** (76–79%) | 78% |
| 2 | Pedestrian | 90–110 km/h | none | 565 | **81%** (78–84%) | 78% |
| 3 | Pedestrian | 80 km/h | none | 892 | **76%** (73–79%) | 77% |
| 4 | Moped <50cc | 80 km/h | obstacle other than a tree | 462 | **66%** (61–70%) | 70% |
| 5 | Motorcycle >50cc | 80 km/h | none | 7,933 | **68%** (67–69%) | 68% |
| 6 | Bicycle | 80 km/h | none | 2,519 | **67%** (65–69%) | 68% |
| 7 | Car | 80 km/h | tree | 4,502 | **65%** (64–66%) | 65% |
| 8 | Bicycle | 90–110 km/h | none | 341 | **60%** (55–65%) | 64% |
| 9 | Moped <50cc | 80 km/h | none | 2,522 | **65%** (63–67%) | 63% |
| 10 | Pedestrian | 60–70 km/h | none | 757 | **63%** (60–66%) | 63% |

Source: the first 10 rows of `results/catboost_check_high_risk_situations.csv`. Speed bands: "80 km/h" is the 71–80 band, "90–110 km/h" is 81–110 and "60–70 km/h" is 51–70.

**Reading.**

- **Every one of the 10 is on a road limited to 60–110 km/h**, mostly 80 km/h, the default limit on French two-lane rural roads without a central barrier since July 2018. On these roads, about 2 out of 3 people involved are killed or seriously injured, almost four times the average.
- **The predicted rates match the observed ones**, within the 95% interval for 9 of the 10 rows (the exception is row 4, where the model predicts 70% for an interval of 61–70%). This agrees with the calibration curve: the risk scores can be read as KSI rates.
- **Rate is not volume.** The riskiest situations are small. A road authority should also look at how many KSI people a situation produces. Over 2019–2023, "car on an 80 km/h road, no obstacle" has a moderate rate (26%) but about **11,100 KSI people**. "Pedestrian on a 50 km/h road" (32%) has about **9,900**. The top row of the table, motorcycle + obstacle, has about 1,850.

## Recommendations for road-safety authorities

Each recommendation follows from the numbers above. Each is a *where to look first*, to be confirmed by local studies before any work is done.

1. **Treat roadside obstacles on 80 km/h roads, starting with trees.** A car occupant who hits a tree on an 80 km/h road is KSI in **65%** of cases (4,502 people). The figure is 26% when no fixed obstacle is hit, and 48% for other obstacles (11,807 people). Priority: inventory trees and rigid obstacles close to the carriageway on 80 km/h departmental roads, then remove them, move them back or shield them with guard rails, starting with the sections that already have obstacle crashes.

2. **Protect motorcyclists on rural roads.** A motorcyclist involved in an accident on an 80 km/h road is KSI in **68%** of cases (7,933 people), and in **78%** after hitting a fixed obstacle (2,375 people). On a 50 km/h road the rate is 27%. Priority: guard rails with a lower motorcyclist screen in bends where motorcycle crashes cluster, and keeping run-off areas clear of obstacles. These are also the roads where awareness campaigns for riders should focus.

3. **Separate pedestrians and cyclists from fast traffic.** Pedestrians hit on 80–110 km/h roads are KSI in **76–81%** of cases, against 32% at 50 km/h and 24% at 30 km/h or less. Cyclists: **67%** on 80 km/h roads, 24% at 50 km/h and 12% at 30 km/h or less. Priority: footpaths and separated cycle tracks along rural roads near villages, protected crossings, and lower limits where people walk or cycle along 80 km/h roads (village edges, bus stops).

4. **In towns, think in volume: pedestrians at 50 km/h and calmer streets.** The *rate* for a pedestrian on a 50 km/h road (32%) is lower than on rural roads, but this group is the **second-largest source of KSI people** (about 9,900 over five years). Pedestrians hit where the limit is 30 km/h or less have a lower rate (24%). Older people are more fragile: the 75+ age band has 33% KSI against 15% for 25–44 year olds (EDA), and age raises the score steadily in the SHAP analysis. Priority: crossing design and crossing times suited to older pedestrians, and 30 km/h zones where pedestrian activity is high. Lighting helps mostly on rural roads: in our model, night adds little once the place is known.

5. **Use the model to rank, not to blame.** The model ranks situations and people by risk. Use it with the table above to choose where to inspect first, and check each choice locally. Do not use the department ranking, or a single person's score, to judge a territory or a road user: those signals mix real risk with recording practices and with who uses which road.

**What we did not check.** The combination "older pedestrian at night" was not measured as one group in our tables. We know that age raises the risk and that night adds little once the place is known, but we give no figure for the combination.

## Demo: what the final model says about one person

`notebooks/06_demo.ipynb` uses the **final CatBoost** (Song's frozen settings and threshold 0.424, fitted on the training years only). It scores one randomly drawn person per road-user type from the test years 2024–2025, and lists the 3 SHAP factors that raise each score the most. The examples are drawn by a fixed rule with `RANDOM_STATE`, without looking at scores or outcomes, and no test metric is computed. Figure: `report/figures/m4c_demo_top_factors.png`.

| Example person (test years) | Score | Flagged (≥ 0.424) | Actual | Top factors raising the score |
|---|---:|---|---|---|
| Car driver, 50 km/h road, in town | 0.003 | no | not KSI | equipment undeterminable, month, no reserved lane (all small) |
| Motorcyclist, 31, 80 km/h road, outside town | 0.654 | yes | KSI | motorcycle, helmet, frontal impact |
| Pedestrian, 22, 50 km/h road, in town | 0.419 | no, just below | not KSI | pedestrian, no equipment, department |
| Cyclist, 32, 30 km/h road, in town | 0.344 | no | **KSI (missed)** | bicycle, equipment undeterminable, hit by a vehicle |
| Moped passenger, 5, 30 km/h road, in town | 0.201 | no | not KSI | moped, equipment undeterminable, hit by a vehicle |

**Reading.** The factors repeat the global picture: road-user type comes first for every unprotected user, followed by the equipment code that goes with it. The motorcyclist on an 80 km/h road is the clear high-risk case. The cyclist hit in a 30 km/h street is a **missed KSI**: low-speed urban crashes are where the model is weakest (training out-of-fold recall 0.75 on 30 km/h roads against 0.96 on 80 km/h roads, `results/m4_catboost_group_errors.csv`), which is the cost of a threshold set for 88% recall rather than 100%. The final model uses `Balanced` class weights, so the score is a ranking score, not a calibrated probability. It is read against the threshold, not as a percentage. The refit matches the frozen test pass only if its scores equal Song's cached probabilities. The notebook checks this whenever `data/m4/final_predictions.joblib` is present.
