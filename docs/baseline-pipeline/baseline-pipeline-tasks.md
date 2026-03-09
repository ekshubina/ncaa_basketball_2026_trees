# Baseline Pipeline Task Checklist

## Summary
- **Last Updated**: 2026-03-09
- **Target**: CV Brier Score < 0.1930
- **Dependencies**: All tasks in Phase 1 must complete before Phases 2–6 can run.

---

## Phase 1: Dependencies & Config

- [ ] **Create `requirements.txt`** — pin `lightgbm`, `pandas`, `numpy`, `scikit-learn`, `pyyaml`, `pyarrow` with minimum versions
- [ ] **Install dependencies** — `pip install -r requirements.txt` into `.venv`
- [ ] **Create `configs/baseline.yaml`** — include: `data_dir`, feature flags (`use_massey`, `use_box_score`, `use_tourney_history`, `use_coach_history`), `model.split_gender`, LightGBM hyperparameters, `cv_folds: 5`, `random_seed`, `submission_stage`, `warn_threshold`, `cache_features: false`

## Phase 2: Data Loader (`src/data_loader.py`)

- [ ] **Stub `load_data()`** — define function signature, add `raise NotImplementedError("load_data is not yet implemented")` as body
- [ ] **Implement `load_data()`** — read all required CSVs using `pandas.read_csv`; return `DataBundle` dict keyed by logical names (`"m_compact"`, `"m_detailed"`, `"massey"`, `"m_seeds"`, `"w_seeds"`, `"m_coaches"`, etc.)
- [ ] **Unify Men/Women schemas** — ensure Men's and Women's frames share column names where possible

## Phase 3: Feature Builder (`src/feature_builder.py`)

- [ ] **Stub `SeedFeatures.transform()`** — `raise NotImplementedError("SeedFeatures.transform is not yet implemented")`
- [ ] **Implement `SeedFeatures.transform()`** — parse seed strings to integers; compute `seed_diff`, `t1_seed`, `t2_seed`
- [ ] **Stub `MasseyFeatures.transform()`** — `raise NotImplementedError("MasseyFeatures.transform is not yet implemented")`
- [ ] **Implement `MasseyFeatures.transform()`** — filter `MMasseyOrdinals` to `RankingDayNum=133`; compute mean/std/min rank per team; produce diff features per pair
- [ ] **Stub `BoxScoreFeatures.transform()`** — `raise NotImplementedError("BoxScoreFeatures.transform is not yet implemented")`
- [ ] **Implement `BoxScoreFeatures.transform()`** — filter detailed results to `DayNum ≤ 132`; compute FG%, assist rate, turnover ratio, net points per team per season; produce diff features per pair
- [ ] **Stub `TourneyHistoryFeatures.transform()`** — `raise NotImplementedError("TourneyHistoryFeatures.transform is not yet implemented")`
- [ ] **Implement `TourneyHistoryFeatures.transform()`** — rolling 5-season window (`Season < S`); compute appearances, wins, win rate, best round, final four count, champion count; produce 6 diff features
- [ ] **Stub `build_features()`** — `raise NotImplementedError("build_features is not yet implemented")`
- [ ] **Implement `build_features()`** — assemble enabled feature groups per config flags into single DataFrame; enforce all diff columns as `lower_id_stat - higher_id_stat`
- [ ] **Add leakage guard assertion** — assert no `DayNum > 132` rows in box-score features and no `RankingDayNum ≠ 133` rows in Massey features before returning

## Phase 4: Model (`src/model.py`)

- [ ] **Stub `train_and_evaluate()`** — `raise NotImplementedError("train_and_evaluate is not yet implemented")`
- [ ] **Implement `train_and_evaluate()`** — create `seed_bucket` column (`t1_seed // 4`); run `StratifiedKFold(n_splits=5)` on `seed_bucket`; fit `LGBMClassifier` per fold; compute `brier_score_loss` per fold and log to stdout; fit final model on full training set; return `(model, mean_brier)`

## Phase 5: Submitter (`src/submitter.py`)

- [ ] **Stub `write_submission()`** — `raise NotImplementedError("write_submission is not yet implemented")`
- [ ] **Implement `write_submission()`** — load `SampleSubmissionStage1.csv` or `SampleSubmissionStage2.csv` per config; build inference feature matrix for all pairs; call `model.predict_proba`; clip to `[0.025, 0.975]`; write `outputs/submission_YYYYMMDD.csv` in Kaggle `SSSS_lowerID_higherID` format for both Men's and Women's pairs
- [ ] **Create `outputs/` directory** — ensure it exists (create at runtime if missing); add `outputs/` to `.gitignore`

## Phase 6: Orchestrator (`run_pipeline.py`)

- [ ] **Implement `run_pipeline.py`** — parse `--config` with `argparse`; call `load_data` → `build_features` (training) → `train_and_evaluate` → `build_features` (inference) → `write_submission`; log wall-clock timing per stage; exit code 1 if CV Brier > `warn_threshold`

## Phase 7: Symmetric Pair Construction

- [ ] **Implement training pair builder** — for each historical tournament game produce two rows: `(lower_id, higher_id, label=1_if_lower_won)` and its mirror; verify equal counts of `label=0` and `label=1`
- [ ] **Verify pair ordering consistency** — confirm training pair ordering (lower ID as team1) matches inference pair ordering in SampleSubmission

## Phase 8: Smoke Test

- [ ] **End-to-end run** — execute `python run_pipeline.py --config configs/baseline.yaml`; confirm no errors and CV Brier < 0.1930 is printed
- [ ] **Submission format check** — verify `outputs/submission_*.csv` has correct columns (`ID`, `Pred`) and row count matches `SampleSubmissionStage1.csv`
- [ ] **Reproducibility check** — run pipeline twice; confirm identical CV score and submission file

---

## Implementation Order
1. Phase 1 (dependencies + config) — unblocks everything else
2. Phase 2 (data loader) — unblocks feature builder
3. Phase 3 stubs first, then implementations — unblocks model
4. Phase 4 (model)
5. Phase 7 (pair construction) — implement alongside Phase 4
6. Phase 5 (submitter)
7. Phase 6 (orchestrator)
8. Phase 8 (smoke test)

## Acceptance Criteria
Each task should be:
- **Testable**: Clear success criteria that can be verified
- **Atomic**: Can be completed independently
- **Specific**: Focused on a single deliverable
- **Actionable**: Has clear implementation steps
