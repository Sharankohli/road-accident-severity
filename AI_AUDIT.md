# AI audit

Mistakes in AI suggestions that we caught, with the cause, the fix and the proof that the fix works.

### A1: "0 always means missing" (M1)
- **Member:** Sharan Raj JANAKIRAMAN · 2026-11-25
- **Mistake:** the data notes treated the code 0 as "missing" in every column.
- **How we found it:** reading each column's dictionary entry and counting the codes: in `obs`, 0 means "no obstacle" (557,062 vehicles); in `secu1`, "no equipment" (77,688 people).
- **Cause:** a general documentation rule trusted without checking each column.
- **Fix:** per-column rules in `clean.py`.
- **Proof:** after cleaning, these counts are unchanged and the NaN counts equal the raw missing codes.

### A2: Month and department in two formats (M1)
- **Member:** Sharan Raj JANAKIRAMAN · 2026-11-25
- **Mistake:** `mois` and `dep` were left untouched, but they are written `1` in 2019–2021 and `01` from 2022, so January became two categories.
- **How we found it:** month distributions looked very different between training and test years.
- **Cause:** values assumed to share one format across years.
- **Fix:** leading zeros removed in `clean.py`.
- **Proof:** one category per month and department in every year.

### A3: Vehicle codes compared in the wrong format (M1)
- **Member:** Sharan Raj JANAKIRAMAN · 2026-11-20
- **Mistake:** vehicle categories matched as `"07"` (dictionary format) while the data writes `"7"`.
- **How we found it:** "Other" was the largest road-user group (about 166,000 people).
- **Cause:** the documentation format trusted without looking at the data.
- **Fix:** leading zeros stripped before every code comparison.
- **Proof:** 144,576 people moved from "Other" to "Car"; cars show a 12.5% KSI rate.

### A4: Downloads that failed silently (M1)
- **Member:** Sharan Raj JANAKIRAMAN · 2026-11-20
- **Mistake:** the download script's URL list had Windows line endings, and one file (`usagers-2022.csv`) arrived truncated with no error.
- **How we found it:** missing files, then a file smaller than its published size.
- **Cause:** no completeness check.
- **Fix:** `download_data.py` checks each file's expected size.
- **Proof:** all 28 files pass; row counts match the published figures.

### A5: Logistic check stopped too early (M2)
- **Member:** Xinyu ZHU · 2026-11-25
- **Mistake:** the logistic-regression check used `max_iter=50` and did not converge.
- **How we found it:** a `ConvergenceWarning` in the output.
- **Cause:** a low iteration limit, and warnings not treated as failures.
- **Fix:** `liblinear`, `max_iter=1000`, `RANDOM_STATE`, warnings turned into errors.
- **Proof:** converged in 8 iterations with no warning.

### A6: Every non-zero equipment code counted as "equipment used" (M2)
- **Member:** Xinyu ZHU · 2026-11-25
- **Mistake:** any non-zero `secu1`/`secu2` code was counted as equipment used, although code 8 means "undeterminable".
- **How we found it:** comparing the rule with the official dictionary (codes 0–9).
- **Cause:** a code's presence was taken as its meaning.
- **Fix:** `belt_or_helmet_recorded` only for codes 1 and 2; "no equipment" only for code 0; other cases left missing.
- **Proof:** tests on codes 0, 1, 2, 8 and missing give the expected flags.

### A7: CatBoost pipeline could not be cloned (M4a)
- **Member:** SONG Haoyu · 2026-11-27
- **Mistake:** `cat_features` was passed as a list, and scikit-learn's `clone()` failed before cross-validation.
- **How we found it:** the notebook stopped at the first real fit.
- **Cause:** only data conversion had been tested, not the estimator itself.
- **Fix:** pass a tuple, plus a test that clones and fits the real pipeline.
- **Proof:** the test passes.

### A8: Data written and read with different environments (M4a)
- **Member:** SONG Haoyu · 2026-11-27
- **Mistake:** the dataset was built with the system Python and read with the pinned one, which failed (PyArrow error).
- **How we found it:** the first data-loading cell of notebook 04 failed.
- **Cause:** two environments used for writing and reading.
- **Fix:** dataset rebuilt with the pinned environment.
- **Proof:** the notebooks load 619,552 training people from the 871,115-person file.

### A9: Wrong code for "tree" in an EDA check (M4a)
- **Member:** SONG Haoyu · 2026-11-27
- **Mistake:** a check labelled `obs=1` as "tree"; the dictionary uses `2`.
- **How we found it:** comparison with the data dictionary and the M1 notebook (56.3% KSI for trees).
- **Cause:** a code recalled instead of looked up.
- **Fix:** `obs=2`, table recomputed (the models were not affected).
- **Proof:** `results/m4_eda_checks.csv` now matches M1.

### A10: Wrong Python version for the environment (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · 2026-11-27
- **Mistake:** the environment was created with Python 3.13 instead of 3.12, so numpy was compiled from source and broke.
- **How we found it:** `make_dataset` crashed inside numpy.
- **Cause:** a successful install was taken as proof the environment was right.
- **Fix:** environment rebuilt with Python 3.12.
- **Proof:** the dataset rebuilds with 871,115 people and 18.1% KSI.

### A11: "Our CatBoost uses ordered boosting" was wrong (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · 2026-11-28
- **Mistake:** the method explanation said our model uses ordered boosting; on CPU the default is Plain.
- **How we found it:** asked the fitted model with `get_all_params()["boosting_type"]`.
- **Cause:** the paper's ideas assumed to be the library's default.
- **Fix:** the report and notebook say we use ordered target statistics but Plain boosting, listed as a limitation.
- **Proof:** the notebook prints `boosting_type used: Plain`.

### A12: Grid search compared models on unequal samples (M3)
- **Member:** Sharan Raj JANAKIRAMAN · 2026-11-28
- **Mistake:** the first grid search never finished; the quick fix tuned each model on a different sample size (100k / 30k / 20k / 10k people), which made logistic regression look best.
- **How we found it:** retrained on all training years, the random forest (0.614) beat logistic regression (0.589).
- **Cause:** computing time solved by changing the data each model saw.
- **Fix:** AutoML v0.2: same samples for every model, dense input for trees, wider grids, results saved per model.
- **Proof:** on the same 20,000 people, forest 0.584 > logistic regression 0.576; on all training years, forest 0.621.

### A13: `row.agg` returned a pandas method (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · 2026-12-06
- **Mistake:** the demo read columns as `row.agg`, which returns the pandas method `Series.agg`, not the column.
- **How we found it:** every example person showed area "?", although `agg` is never missing.
- **Cause:** attribute access on a column that shares its name with a pandas method.
- **Fix:** columns read with `row["agg"]`.
- **Proof:** the demo shows "inside" or "outside built-up area" for each person.

### A14: A count in the report did not match the table (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · 2026-12-06
- **Mistake:** a draft said predictions fall inside the observed interval for "8 of 10" situations.
- **How we found it:** checking each row against the CSV.
- **Cause:** a count read too quickly from the table.
- **Fix:** corrected to 9 of 10, naming the exception (row 4).
- **Proof:** only row 4 falls outside its interval in the CSV.
