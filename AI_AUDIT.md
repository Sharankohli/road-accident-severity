# AI AUDIT

Real mistakes made by AI tools that we caught (target: at least 4, at least 1 per member).

## Entry template

### A<n>: <short title>
- **Member:** 
- **Date:** YYYY-MM-DD
- **What the AI produced:** 
- **How we detected it:** 
- **Root cause:** 
- **Fix:** 
- **Proof the fix works:** (numbers, test, plot)

---

### A1: "0 always means missing" would have erased real information
- **Member:** Sharan Raj JANAKIRAMAN (M1)
- **Date:** 2026-11-25
- **What the AI produced:** the AI's first data notes (`docs/DATA_FACTS.md`, finding 3) listed `0` as one of the codes meaning "missing", following the general sentence in the official dictionary. Applied to every column, this would have turned real answers into NaN.
- **How we detected it:** before writing `src/data/clean.py`, we read the dictionary entry of each column and counted the raw codes. In `obs` 0 means "no fixed obstacle" (557,062 vehicles), in `secu1` 0 means "no safety equipment" (77,688 people); `choc`, `obsm`, `infra`, `situ`, `vosp`, `locp` are similar.
- **Root cause:** a general rule from the documentation was trusted without checking each column's own code list.
- **Fix:** per-column rules in `clean.py` (`ZERO_IS_REAL`, `ZERO_IS_MISSING`).
- **Proof the fix works:** after cleaning, `obs == "0"` = 557,062 and `secu1 == "0"` = 77,688 (unchanged); NaN counts equal the raw code counts, e.g. `catv` 1,823 = 1,804 zeros + 19 × "-1", `manv` 42,312 = 42,093 + 219.

### A2: Month and department written in two formats across years
- **Member:** Sharan Raj JANAKIRAMAN (M1)
- **Date:** 2026-11-25
- **What the AI produced:** the first version of `src/data/clean.py` listed `mois`, `jour`, `dep`, `com` as "untouched" columns. But the files write them as `1` in 2019–2021 and `01` from 2022, so January became two different categories.
- **How we detected it:** the drift check in `notebooks/01_data_audit_eda.ipynb` (section 7) showed a huge train/test difference for `mois` (total variation distance 0.29), which is impossible for months.
- **Root cause:** the AI assumed these columns had a stable format and did not check the values per year.
- **Fix:** removed them from `UNTOUCHED`, so they get the same leading-zero normalisation as the other code columns.
- **Proof the fix works:** after the fix `mois` has 12 distinct values and its drift fell from 0.29 to 0.03; `dep` values appear identically in train and test.

### A3: Vehicle codes compared with the wrong format
- **Member:** Sharan Raj JANAKIRAMAN (M1)
- **Date:** 2026-11-20
- **What the AI produced:** an exploratory analysis script mapped vehicle categories using the dictionary's format (`"07"` = car), but the data writes `"7"`.
- **How we detected it:** the group "Other" was implausibly the largest road-user group (about 166,000 people in 2024–2025).
- **Root cause:** the documentation's formatting was trusted without looking at the actual values.
- **Fix:** strip leading zeros before comparing codes (kept in `clean.py` for every code column).
- **Proof the fix works:** 144,576 car occupants (2024–2025) moved from "Other" to "Car"; "Other / unknown" became a small group, and cars now show a KSI rate of 12.5% (see the EDA notebook, section 4).

### A4: Downloads that failed silently
- **Member:** Sharan Raj JANAKIRAMAN (M1)
- **Date:** 2026-11-20
- **What the AI produced:** a download script whose URL list contained Windows line endings (`\r`), so all 28 downloads failed at first; on the retry, `usagers-2022.csv` arrived truncated (about 10 MB of 13 MB) without any error.
- **How we detected it:** missing files, then a file size smaller than the size published on data.gouv.fr.
- **Root cause:** no check that downloaded files were complete.
- **Fix:** `scripts/download_data.py` stores the verified size of every file and refuses a file of the wrong size.
- **Proof the fix works:** the script reports "ok" for all 28 files; `usagers-2022.csv` = 13,013,255 bytes; the loader's row counts match the verified figures (e.g. 871,534 people).

### A5: Logistic smoke-test iteration limit was too low
- **Member:** Xinyu ZHU (M2)
- **Date:** 2026-11-25
- **What the AI produced:** the first local logistic-regression smoke command used `max_iter=50`. The estimator's `.fit()` returned, but scikit-learn emitted a `ConvergenceWarning`; treating return without inspecting warnings as success would have overstated the check.
- **How we detected it:** the actual `.venv/bin/python` command output contained `lbfgs failed to converge after 50 iteration(s)`.
- **Root cause:** the smoke-test configuration imposed an arbitrary low iteration limit and did not initially promote convergence warnings to failures.
- **Fix:** reran with `solver="liblinear"`, `max_iter=1000`, `RANDOM_STATE` from `src/config.py`, and `ConvergenceWarning` promoted to an error. The notebook uses the same guarded configuration.
- **Proof the fix works:** the sample training pipeline completed without a convergence warning in 8 iterations (1,503 training rows, 170 transformed features). This is only an interface smoke test; it reports no model score. Entry left for M2 review.

### A6: Safety-equipment flag initially treated every nonzero code as equipment used
- **Member:** Xinyu ZHU (M2)
- **Date:** 2026-11-25
- **What the AI produced:** the first feature implementation mapped any nonzero value in `secu1`/`secu2` to `equipment_present`. The official ONISR dictionary defines equipment codes 0–9, including 8 for undeterminable equipment. [ONISR data dictionary, p. 12](https://www.onisr.securite-routiere.gouv.fr/sites/default/files/2022-11/Description%20des%20bases%20de%20donn%C3%A9es%20annuelles_2021_1.pdf#page=12)
- **How we detected it:** a final schema/semantics review compared the feature rule against the documented meanings in `M2_GUIDE.md` and the limited descriptions in `DATA_DICTIONARY.md`.
- **Root cause:** code presence was incorrectly equated with known equipment use without a complete code mapping.
- **Fix:** `belt_or_helmet_recorded` is positive when either field contains 1 (belt) or 2 (helmet). The no-equipment flag requires `secu1=0` with `secu2=0` or missing. Both flags remain missing for other combinations. Raw `secu1`/`secu2` remain categorical inputs.
- **Proof the fix works:** focused assertions used codes 0, 1, 2, and 8 (undeterminable), plus missing values. The no-equipment case and belt-or-helmet cases produced their respective flags, and the code 8 and missing-only cases remained NaN. Both preprocessing variants then fit and transformed all 495 held-out sample rows (170 transformed columns). Entry left for M2 review.

### A7: CatBoost's categorical-feature list broke sklearn cloning
- **Member:** SONG Haoyu (M4)
- **Date:** 2026-11-27
- **What the AI produced:** the first `catboost_pipeline()` passed `cat_features=CATEGORICAL_FEATURES`, a Python list, to CatBoost. The pipeline looked compatible with sklearn, but `clone()` raised `RuntimeError: ... constructor either does not set or modifies parameter cat_features` before cross-validation could fit a model.
- **How we detected it:** executing `05_catboost_interpretation.ipynb` reached the real grouped-CV fit and failed. A minimal check reproduced the error with a list and succeeded with a tuple.
- **Root cause:** this CatBoost/sklearn combination copies the mutable parameter container in a way that fails sklearn's constructor-identity check. Checking only frame conversion was not enough to verify estimator compatibility.
- **Fix:** pass `tuple(CATEGORICAL_FEATURES)` and add `test_catboost_pipeline_clones_and_fits_real_estimator` in `tests/test_m4.py`.
- **Proof the fix works:** the regression test clones the actual pipeline, fits CatBoost on a small mixed-type table with missing categories, and verifies two-class probabilities. This is an interface test, not a model-performance claim.

### A8: The default Python wrote a Parquet file the pinned environment could not read
- **Member:** SONG Haoyu (M4)
- **Date:** 2026-11-27
- **What the AI produced:** the data-generation command initially used the system `python`, while the notebooks used the project's pinned Python 3.12 environment. Reading the resulting file with PyArrow 19.0.0 failed with `OSError: Repetition level histogram size mismatch`.
- **How we detected it:** the first cell that loaded the real dataset in `04_ensembles.ipynb` failed, before any model training.
- **Root cause:** the AI did not use the same dependency environment to write and read the processed dataset.
- **Fix:** regenerate it with `.venv/bin/python -m src.data.make_dataset` and use that environment for notebook execution.
- **Proof the fix works:** the notebooks subsequently loaded 619,552 training people from the rebuilt 871,115-person dataset. The raw files and the project split were not changed.

### A9: A tree-obstacle EDA check used the wrong code
- **Member:** SONG Haoyu (M4)
- **Date:** 2026-11-27
- **What the AI produced:** the initial CatBoost notebook labelled `obs=1` as a tree obstacle in a training-EDA cross-check.
- **How we detected it:** a review against `src/data/DATA_DICTIONARY.md` and the executed M1 notebook showed that trees use code `2`; M1's tree rate was 56.3% for 11,123 training people.
- **Root cause:** the AI recalled a category code instead of checking the project's documented mapping.
- **Fix:** use `obs=2` and recompute the table from the training rows. The raw obstacle feature used by the models was already categorical and was not remapped, so this affected only the explanatory EDA check.
- **Proof the fix works:** `results/m4_eda_checks.csv` and the executed CatBoost notebook show the corrected tree-obstacle count and rate, which can be compared directly with M1.

### A10: Virtual environment created with the wrong Python version
- **Member:** FOTSING TANKOU DAN KATEL (M4b)
- **Date:** 2026-11-27
- **What the AI produced:** the AI set up the environment with Python 3.13, the newest version installed on the laptop, although `requirements.txt` says "Python 3.12". `pip install -r requirements.txt` did not fail: no numpy 2.0.2 wheel exists for 3.13, so pip silently compiled numpy from source.
- **How we detected it:** `python -m src.data.make_dataset` crashed inside numpy (`OverflowError: cannot convert longdouble infinity to integer` in `numpy/_core/getlimits.py`). The source-built numpy was broken.
- **Root cause:** the version line at the top of `requirements.txt` was not checked; a successful install was taken as proof the environment was right.
- **Fix:** installed Python 3.12.10 and rebuilt `.venv` with the pinned versions (numpy 2.0.2 installed from an official wheel this time).
- **Proof the fix works:** `make_dataset` then rebuilt `persons.parquet` with 871,115 people, 46 columns and a KSI rate of 18.1%, the same figures as the README.

### A11: "CatBoost uses ordered boosting" was not true for our runs
- **Member:** FOTSING TANKOU DAN KATEL (M4b)
- **Date:** 2026-11-28
- **What the AI produced:** the AI-assisted M4 guide and the AI's first explanation of the method said that our CatBoost model avoids prediction shift with **ordered boosting**, one of the two ideas of the paper. A paper summary built on that would have described a mechanism our model does not use.
- **How we detected it:** before writing the paper summary, we asked the fitted model which mode it used: `model.get_all_params()["boosting_type"]`.
- **Root cause:** the paper's ideas were taken as the library's default behaviour. In `catboost==1.2.10` on CPU the default `boosting_type` is `"Plain"` (we checked it on 10,000 and 80,000 rows). Only the ordered target statistics for categories are always on.
- **Fix:** the notebook (`notebooks/05c_catboost_independent_check.ipynb`, section 1) and the module docstring now state that our models use ordered target statistics but not ordered boosting. This is listed as a limitation (`boosting_type="Ordered"` could be compared, but it is much slower).
- **Proof the fix works:** the notebook prints `boosting_type used: Plain` from the saved fold-1 model, and the text matches that output.


### A12: Grid search tuned on unequal samples gave a wrong model ranking
- **Member:** Sharan Raj JANAKIRAMAN (M3)
- **Date:** 2026-11-28
- **What the AI produced:** the AI's first AutoML v0.1 design (`src/models/automl.py`) did not finish in 2 hours: it saved results only at the end, gave trees a sparse one-hot matrix (about 25 s per depth-8 tree on 80,000 people) and searched a linear SVM with C = 10 that did not converge. The AI's quick fix shrank the samples per model (logistic regression 100,000 people, trees 30,000, kNN 20,000, SVM 10,000). The Week 3 conclusion "logistic regression is the best course model" (0.590 vs random forest 0.580) came from that unfair comparison.
- **How we detected it:** the M4 run retrained the v0.1 best settings on all training years: random forest reached 0.614 and the decision tree 0.583 (0.530 on 30,000), above or close to logistic regression (0.589). The ranking depended on sample size, not on the models.
- **Root cause:** computing time was solved by changing the data each model saw, which breaks the "same data, same folds" rule needed to compare models.
- **Fix:** AutoML v0.2 (`src/models/automl_v2.py`, `notebooks/03b_automl_v02.ipynb`): logistic regression, tree and forest tuned on the same 100,000 people; kNN and SVM on the same 20,000; all five tuned models scored on one identical 20,000 sample; dense input for trees, wider grids, no SVM iteration cap, results saved after each model; best settings retrained out-of-fold on all 619,552 training people. Test years not used.
- **Proof the fix works:** same 20,000 people: random forest 0.584 > SVM 0.582 > logistic regression 0.576 > kNN 0.540 > tree 0.520. Same 100,000 people: forest 0.604 > logistic regression 0.590. All training years: forest with v0.2 settings 0.621 (v0.1 settings 0.614), logistic regression 0.589. The whole search ran in about 75 minutes instead of not finishing.

### A13: The demo profile read `row.agg` and got a pandas method, not the column
- **Member:** FOTSING TANKOU DAN KATEL (M4b)
- **Date:** 2026-12-06
- **What the AI produced:** the first version of `profile()` in `src/evaluation/demo.py` read each column with attribute access (`row.age`, `row.agg`, ...). Every example person was described as area "?", although `agg` is never missing in the data.
- **How we detected it:** a smoke test of the demo helpers on 5 test-year people printed "?" for the area of all five, which is impossible: `agg` has only the values "1" and "2" for all 871,115 people.
- **Root cause:** `agg` is also the name of a pandas method (`Series.agg`), so `row.agg` returns the method and its string matches no code. Attribute access silently returns the wrong object when a column shares its name with a pandas attribute.
- **Fix:** every column in `profile()` and `pick_people()` is now read with `row["..."]`, and the docstring explains why.
- **Proof the fix works:** the executed `notebooks/06_demo.ipynb` shows "inside built-up area" or "outside built-up area" for each example person.

### A14: A count in the report text did not match the table it described
- **Member:** FOTSING TANKOU DAN KATEL (M4b)
- **Date:** 2026-12-06
- **What the AI produced:** the first draft of `report/sections/m4c_interpretation_recommendations.md` said that the predicted KSI rate falls inside the 95% interval of the observed rate "for 8 of the 10" riskiest situations.
- **How we detected it:** each number of the draft was checked against `results/catboost_check_high_risk_situations.csv`. Only row 4 (moped, 80 km/h, obstacle: predicted 0.702, interval 0.611–0.698) falls outside the interval, so the right count is 9 of 10.
- **Root cause:** the AI wrote the count from a quick look at the table instead of checking each row.
- **Fix:** the text now says 9 of 10 and names the exception. The top-10 table itself was generated by code from the CSV, not typed by hand.
- **Proof the fix works:** the predicted value lies between `observed_ci_low` and `observed_ci_high` for rows 1–3 and 5–10 of the CSV, and not for row 4.
