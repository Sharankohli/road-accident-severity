<!-- Owner: FOTSING TANKOU DAN KATEL (M4b). Report section. Sources: notebooks/05c_catboost_independent_check.ipynb,
     results/catboost_check_*.csv, results/catboost_train.csv, results/final_test.csv, results/m4_final_by_year.csv. -->

# CatBoost and the paper

## The paper in brief

L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, A. Gulin, *CatBoost: unbiased boosting with categorical features*, NeurIPS 2018 ([arXiv:1706.09516](https://arxiv.org/abs/1706.09516)).

**Why it fits our problem.** 32 of our 41 input columns are categories: department, road type, manoeuvre, safety equipment and so on. Gradient boosting needs numbers. One-hot encoding creates hundreds of sparse columns (about 100 departments alone). *Target encoding*, which replaces a category by its mean KSI rate, uses the label of the row being encoded. This is target leakage: a rare category "contains" its own answer. The paper calls the gap this creates between training and new data a **prediction shift**.

**Two ideas against prediction shift.**

1. **Ordered target statistics.** Rows are put in a random order. Row *k* is encoded with the KSI rate of its category computed only on the rows **before** it, plus a prior:
   $\hat{x}_k = \dfrac{\sum_{j<k,\ x_j = x_k} y_j + a\,p}{\#\{j<k,\ x_j = x_k\} + a}$.
   A row's own label is never used, and no data has to be set aside for the encoding. Several random orders reduce the noise for the first rows.
2. **Ordered boosting.** In classic boosting, the residual of a row is computed by a model already trained on that row, so residuals are too optimistic. Ordered boosting computes the residual of row *k* with a model trained only on the rows before it.

**Other design choices.** The trees are *oblivious* (the same split is used across a whole level), which makes them fast and regularises them. CatBoost also builds combinations of categories greedily, for example road user × road type.

**Results reported.** On public classification datasets, CatBoost obtains a lower log-loss than XGBoost and LightGBM. Ablations show that removing either ordered idea makes the results worse.

**Limits named by us.** CatBoost is slower to train than LightGBM on CPU, and ordered boosting is costly on large data. Predicted probabilities are not guaranteed to be calibrated. Like every boosting model, it is harder to read than a logistic regression, hence the interpretation section.

## An independent check: two implementations, same score

Two team members built CatBoost separately, with different code and different searches. Both followed the same protocol: training years 2019–2023 only, the shared 5 folds grouped by accident, PR-AUC as the main score and the F2 threshold chosen on out-of-fold predictions.

| | Final model (M4a, Song) | Independent check (M4b, Fotsing) |
|---|---|---|
| Code | `src/models/catboost_model.py`, notebook 05 | `src/models/catboost_check.py`, notebook 05c |
| Settings tested | 4 (predeclared) | 17 (two-stage search on 99,999 people drawn as whole accidents) |
| Best setting | depth 8, learning rate 0.1, `l2_leaf_reg` 5, 500 trees, `Balanced` class weights | depth 8, learning rate 0.03, `l2_leaf_reg` 1, 1,000 trees, no class weights |
| Out-of-fold PR-AUC, 619,552 training people | **0.6469** | **0.6471** |
| ROC-AUC | 0.890 | 0.889 |
| F2 threshold (training out-of-fold) | 0.424 | 0.147 |
| Recall / precision at that threshold | 0.871 / 0.429 | 0.869 / 0.427 |

**Reading.**

- The two scores differ by **0.0002**, far less than the fold-to-fold standard deviation (about 0.005). Two separate implementations, with different settings, reach the same PR-AUC. The result therefore does not depend on one person's code or on one lucky setting.
- Different settings giving the same score is itself a finding: CatBoost sits on a **plateau** here. In the 17-setting search, the 10 best settings were within 0.005 PR-AUC of each other (0.628 to 0.633), which is inside the fold-to-fold noise.
- The two thresholds look very different (0.424 vs 0.147), but they describe the same operating point (recall 0.87, precision 0.43). `Balanced` class weights push every score up, so the threshold moves up with them. Without weights, the scores of the check model are calibrated: mean predicted 0.180 against an observed KSI rate of 0.180, with a largest gap between calibration bins of 0.007. This is why the risk table in the next section uses the check model's predictions as KSI rates.

**Which model is final.** The final model is **Song's CatBoost**. It was frozen in `results/m4_final_plan.json` and scored **once** on the test years 2024–2025:

| Test years 2024–2025 | PR-AUC (95% accident-bootstrap interval) |
|---|---|
| CatBoost (final) | **0.630** (0.626–0.635) |
| Logistic baseline | 0.575 (0.570–0.580) |
| Paired gain, CatBoost minus baseline | **+0.055** (0.052–0.058) |
| No-skill level (KSI prevalence) | 0.18 |

The score is stable between the two test years: 0.636 in 2024 and 0.625 in 2025. At the frozen threshold, recall is 0.88 and precision 0.41. The test years cannot be used a second time, so the independent model was **not** scored on them. Its role is to confirm the training-year result, not to compete for the final slot.

## Limitation: Plain boosting, not ordered boosting

Our CatBoost models use **only one of the paper's two ideas**.

- **Ordered target statistics are on.** CatBoost always uses them for categorical columns, and both implementations pass the 32 categories natively, without one-hot encoding.
- **Ordered boosting is off.** Both models train with `boosting_type="Plain"`. The final model sets it explicitly to save CPU time. The check model got it by default: we had assumed it used ordered boosting, then asked the fitted model with `get_all_params()["boosting_type"]` and found `Plain` (AI_AUDIT A11).

**Consequence.** Our results test CatBoost's handling of categories, not the full method of the paper. We did not compare against `boosting_type="Ordered"`: on 619,552 people and 5 folds, it is several times slower. The paper's own experiments suggest that ordered boosting matters most on small datasets, so the expected gain here is small, but **we did not measure it**. A fair next step would be one grouped-fold comparison of Plain vs Ordered at the frozen setting, on the training years only.
