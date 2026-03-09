# Baseline Pipeline Implementation Plan

## Overview
Build the full end-to-end ML pipeline from scratch: install dependencies, scaffold all modules with `NotImplementedError` stubs, then implement each stage in order. The pipeline reads raw Kaggle CSVs, engineers features (seed, Massey, box-score, tourney history), trains a LightGBM classifier with 5-fold stratified CV, and writes a competition-ready submission file. Target: CV Brier Score < 0.1930. All triggered by a single `python run_pipeline.py --config configs/baseline.yaml` command.

## Goals
1. Produce a runnable, single-command pipeline with reproducible results.
2. Engineer leakage-free features (regular-season `DayNum ≤ 132`, Massey `RankingDayNum = 133`, tourney history `Season < S`).
3. Report CV Brier Score at runtime and beat the seed-only baseline of 0.1930.
4. Keep all modules stateless and swappable via config flags.
5. Every public stub raises `NotImplementedError` until implemented, ensuring loud failures over silent bugs.

## Non-Goals
1. Hyperparameter tuning beyond the baseline YAML config.
2. Ensembling or stacking models.
3. Women's coach history features (no `WTeamCoaches` data exists).
4. A web UI or serving layer.

---

## Implementation Steps

### Phase 1: Dependencies & Config

1. Create `requirements.txt` pinning `lightgbm`, `pandas`, `numpy`, `scikit-learn`, `pyyaml`, `pyarrow`; install into `.venv`.
2. Create `configs/baseline.yaml` declaring all knobs: data paths, feature flags (`use_massey`, `use_box_score`, `use_tourney_history`, `use_coach_history`, `model.split_gender`), LightGBM hyperparameters, `cv_folds: 5`, `random_seed`, `submission_stage`, `warn_threshold`, `cache_features`.

### Phase 2: Data Loader (`src/data_loader.py`)

1. Define `load_data(config: dict) -> DataBundle` with `raise NotImplementedError("load_data is not yet implemented")` as the initial body.
2. Implement: read all required CSVs once using `pandas.read_csv`; return a dict keyed by logical names (`"m_compact"`, `"m_detailed"`, `"massey"`, `"m_seeds"`, `"w_seeds"`, etc.); enforce unified column schema for Men/Women frames where possible.

### Phase 3: Feature Builder (`src/feature_builder.py`)

1. Define four feature-group classes, each with a `transform(data, pairs, season) -> pd.DataFrame` stub raising `NotImplementedError`:
   - `SeedFeatures` — `seed_diff`, `t1_seed`, `t2_seed` (always enabled).
   - `MasseyFeatures` — mean/std/min rank across all systems at `RankingDayNum=133`; diff per pair.
   - `BoxScoreFeatures` — per-team season averages (FG%, assist rate, turnover ratio, net points) from `DayNum ≤ 132`; diff per pair.
   - `TourneyHistoryFeatures` — 5-season rolling counts (wins, appearances, round reached, upsets); enabled via `use_tourney_history` flag.
2. Implement each class with leakage guards; all diff columns follow `team1_stat - team2_stat` (lower ID minus higher ID).
3. Define top-level `build_features(data, pairs, config) -> pd.DataFrame` that assembles enabled feature groups into a single DataFrame.

### Phase 4: Model (`src/model.py`)

1. Define `train_and_evaluate(feature_matrix: pd.DataFrame, config: dict) -> tuple[LGBMClassifier, float]` stub raising `NotImplementedError("train_and_evaluate is not yet implemented")`.
2. Implement: create `seed_bucket` stratification column (groups of 4 adjacent seeds); run `StratifiedKFold(n_splits=5)`; compute out-of-fold Brier Score per fold and mean; fit final model on full training set; log all scores to stdout.

### Phase 5: Submitter (`src/submitter.py`)

1. Define `write_submission(model, data: DataBundle, config: dict) -> Path` stub raising `NotImplementedError("write_submission is not yet implemented")`.
2. Implement: build inference feature matrix from `SampleSubmission` pairs (Stage 1 or 2 per config); call `model.predict_proba`; clip probabilities to `[0.025, 0.975]`; write `outputs/submission_YYYYMMDD.csv` in Kaggle `SSSS_lowerID_higherID` format covering both Men's and Women's pairs.

### Phase 6: Orchestrator (`run_pipeline.py`)

1. Implement thin top-level script: parse `--config` with `argparse`; call each module in order (`load_data` → `build_features` → `train_and_evaluate` → `write_submission`); log wall-clock timing per stage; exit with code 1 if CV Brier > `warn_threshold`.

---

## Success Criteria
1. `python run_pipeline.py --config configs/baseline.yaml` completes without error.
2. CV Brier Score printed to stdout is below 0.1930.
3. `outputs/submission_YYYYMMDD.csv` matches the Kaggle submission format exactly.
4. Running the pipeline twice with the same seed produces identical CV scores and submission files.
5. All unimplemented stubs raise `NotImplementedError` with a descriptive message before any logic is added.

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Feature leakage (DayNum > 132 or wrong Massey snapshot) | High | Assert in `feature_builder.py` before returning; add unit test |
| Label-flip bug in symmetric pair construction | High | Verify pair construction produces equal counts of label=0 and label=1 |
| Women's data missing coach table | Medium | `CoachHistoryFeatures` skips Women's pairs gracefully (returns zeros) |
| LightGBM not installed in `.venv` | High | `requirements.txt` + install step as Phase 1 |
| Parquet cache stale after feature changes | Low | `cache_features: false` in baseline config; document invalidation process |
