# Prompt log

Our most important AI prompts: one or more per member. Each shows a short first prompt, what went wrong, and the more precise prompt we used next.

### P1: Building the person-level dataset (M1)
- **Member:** Sharan Raj JANAKIRAMAN · **Date:** 2026-11-25 · **Tool:** Claude Code
- **Goal:** turn the 28 ONISR CSV files into one clean table, one row per person, with the KSI target.
- **First prompt:** "Let's start my M1 part."
- **Problem:** too vague. It left open what "missing" means, how to join tables that are not one-to-one, and which columns leak the answer.
- **Better prompt:** one row per person; target KSI = `grav` in {2, 3}, then drop `grav`; check missing codes column by column in the official dictionary; joins must not change the number of people; EDA on 2019–2023 only; compare row counts after each step.
- **Result:** per-column missing rules (A1), one location row per accident, month and department format fixed (A2).

### P2: Split, features and preprocessing (M2)
- **Member:** Xinyu ZHU · **Date:** 2026-11-25 · **Tool:** GitHub Copilot
- **Goal:** year split, folds grouped by accident, row-wise features and a preprocessing pipeline fitted inside each fold.
- **First prompt:** a long request with the file layout and data rules, but no settings for the test run.
- **Problem:** the logistic-regression check used `max_iter=50` and did not converge; the equipment flag counted every non-zero code as "equipment used".
- **Better prompt:** use `RANDOM_STATE`, `liblinear`, `max_iter=1000` and treat warnings as errors; build the equipment flags only from documented codes; never tune or score on 2024–2025.
- **Result:** the check converged in 8 iterations; equipment flags limited to documented codes (A5, A6).

### P3: Ensembles, CatBoost and final test (M4a)
- **Member:** SONG Haoyu · **Date:** 2026-11-27 · **Tool:** OpenAI Codex
- **Goal:** ensembles, accident-level confidence intervals, CatBoost and the final comparison in notebooks.
- **First prompt:** "完成m4a" (complete M4a).
- **Problem:** the CatBoost pipeline could not be cloned by scikit-learn (A7), and the data file was written with a different PyArrow version (A8).
- **Better prompt:** "Use notebooks, complete all M4 tasks, explanations in plain English", then the task list: reuse M3's best settings, folds grouped by accident, nested stacking, test years only in a frozen final plan.
- **Result:** tuple instead of list for `cat_features`, data rebuilt with the pinned environment, final test scored once.

### P4: Independent CatBoost check (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · **Date:** 2026-11-27 · **Tool:** Claude Code
- **Goal:** CatBoost with a short paper summary, scored like the other models on the training years, plus interpretation.
- **First prompt:** "This is my task: get the project from git, do what is needed and push on another branch."
- **Problem:** it did not say which half of M4 was mine or which rules applied, so the usual traps stayed open: tuning on the test years, early stopping on the scoring fold, ungrouped folds.
- **Better prompt:** "My part is M4b; follow `M4_GUIDE.md`": training years only, shared grouped folds, PR-AUC, raw categories passed to CatBoost, tuning on about 100,000 people drawn as whole accidents, no test years.
- **Result:** two-stage search (17 settings), no early stopping, importance measured on unseen accidents only.

### P5: Recommendations and demo (M4b)
- **Member:** FOTSING TANKOU DAN KATEL · **Date:** 2026-12-06 · **Tool:** Claude Code
- **Goal:** recommendations for road authorities, two report sections, a demo and slides.
- **First prompt:** the Week 4 task list pasted as-is.
- **Problem:** the demo needs the final fitted model, but the frozen test pass only saved probabilities.
- **Better prompt:** no new computation for the recommendations; "associations, not causes"; refit the final model with the frozen settings on 2019–2023 only; no test metric.
- **Result:** demo with the frozen settings and threshold; two mistakes caught (A13, A14).

### P6: Feature selection and leakage demonstrations (M2)
- **Member:** Xinyu ZHU · **Date:** 2026-11-27 · **Tool:** OpenAI Codex (VS Code)
- **Goal:** compare mutual information and L1 feature selection and run three data leakage demonstrations.
- **First prompt (excerpt):** "For this first phase, perform repository inspection and preparation only."
- **Follow-up prompts (excerpts):** "Generate the five grouped CV folds once and reuse the exact same indices for every configuration." Later: "Proceed with Phase 4: implement and execute the three data leakage demonstrations required by M2_WEEK3_GUIDE.md."
- **Constraints:** use only 2019–2023 and keep 2024–2025 held out. Reuse the same five accident-grouped folds for all seven feature-selection configurations and fit preprocessing and selection inside each training fold. Clearly label deliberate leakage in the preprocessing, feature-selection, and grouping demonstrations.
- **Result:** all seven configurations and three demonstrations ran. Mean training-CV PR-AUC was 0.588896 with all features and 0.588511 with L1 `C=0.02`, which kept 250.4 of 394 features on average. This comparison is descriptive. A fresh-kernel run reproduced all 35 configuration fold scores and 30 leakage fold scores to six decimal places.
