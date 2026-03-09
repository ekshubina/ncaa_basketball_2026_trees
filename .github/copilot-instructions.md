# NCAA Basketball 2026 — Copilot Instructions

## Project Goal

Kaggle competition: predict NCAA Men's and Women's tournament game outcomes (probability P(T1 wins)) using a LightGBM pipeline. The current best CV Brier score is **0.1738**; the seed-only baseline is 0.1930. Lower is better.

## Run the Pipeline

```bash
source .venv/bin/activate
python run_pipeline.py --config configs/baseline.yaml
```

The pipeline runs 5 stages: load data → build training pairs → build features → train/CV → write submission CSV to `outputs/submission_YYYYMMDD.csv`. Exit code 1 if CV Brier exceeds `warn_threshold` in config.

## Architecture

| Module | Role |
|--------|------|
| `src/data_loader.py` | Reads CSVs into a `DataBundle` dict (no filtering). Keys: `"m_compact"`, `"massey"`, `"m_seeds"`, etc. |
| `src/feature_builder.py` | 4 feature-group classes + `build_features()` orchestrator. Each class exposes `transform(data, pairs, season)` → DataFrame. |
| `src/model.py` | Wraps `LGBMClassifier`; 5-fold stratified CV on `seed_bucket`; returns model + mean Brier + feature column list. |
| `src/submitter.py` | Builds inference feature matrix, predicts, clips to `[0.025, 0.975]`, writes submission CSV. |
| `run_pipeline.py` | Top-level orchestrator; parses `--config baseline.yaml`. |
| `configs/baseline.yaml` | All hyperparams + feature flags. No hard-coded values in src/. |

## Key Invariants — Do Not Break

- **Canonical pair ordering**: `T1TeamID < T2TeamID` always. Label = 1 if lower ID won. Enforced at pair-build time.
- **Symmetric training pairs**: Every game → 2 rows (`winner_id < loser_id, label=1`) and (`loser_id, winner_id, label=0`). Classes auto-balanced.
- **Leakage guards** (runtime assertions must remain):
  - `BoxScoreFeatures`: only `DayNum ≤ 132` (pre-tournament regular season)
  - `MasseyFeatures`: only `RankingDayNum == 133` (selection day snapshot)
  - `TourneyHistoryFeatures`: strict `Season < S` filter — never include current season
- **TeamID ranges**: Men's 1000–1999, Women's 3000–3999. Used for gender detection.
- **Women's null handling**: Massey and coach-history features are zeroed for Women's pairs — data isn't available, not a bug.

## Feature Engineering Conventions

All features are expressed as **diffs**: `t1_stat − t2_stat` (lower TeamID minus higher TeamID).

| Group | Features | Toggle |
|-------|----------|--------|
| `SeedFeatures` | `t1_seed`, `t2_seed`, `seed_diff` | always on |
| `MasseyFeatures` | `massey_mean_diff`, `massey_std_diff`, `massey_min_diff` | `use_massey` |
| `BoxScoreFeatures` | `fg_pct_diff`, `assist_rate_diff`, `to_ratio_diff`, `net_pts_diff` | `use_box_score` |
| `TourneyHistoryFeatures` | `appearances_diff`, `wins_diff`, `win_rate_diff`, `best_round_diff`, `final_four_count_diff`, `champion_count_diff` | `use_tourney_history` |

Plus 1 shared `gender` feature (0 = Men's, 1 = Women's). Total: 17 features when all enabled.

Adding a new feature group: create a class with `transform(data, pairs, season) → DataFrame`, register it in `build_features()`, and add a flag in `baseline.yaml`.

## Config

`configs/baseline.yaml` controls everything: feature flags, LightGBM hyperparams (`n_estimators`, `learning_rate`, `max_depth`, etc.), `cv_folds`, `random_seed`, `submission_stage`, and `warn_threshold`. Never hard-code these values in `src/`.

## Output Format

```
ID,Pred
2026_1101_1102,0.4531   # SSSS_T1TeamID_T2TeamID, P(T1 wins)
```

Predictions clipped to `[0.025, 0.975]` to avoid log-loss extremes. ~18K rows per submission.

## Tech Stack

- **LightGBM** ≥ 4.0 — gradient boosting classifier
- **pandas** ≥ 2.0 — data wrangling
- **scikit-learn** ≥ 1.4 — `StratifiedKFold`, `brier_score_loss`
- **PyYAML** ≥ 6.0 — config parsing
- **pyarrow** ≥ 15.0 — optional parquet caching (`cache_features: false` by default)

## Docs

- `docs/Overview.md` — competition overview and goals
- `docs/system-design-baseline-pipeline.md` — full pipeline design
- `docs/baseline-pipeline/` — context, plan, and task files for the baseline build
- `docs/tourney-history-features/` — context, plan, and tasks for the tourney history feature group
- `docs/EDA Results.md` — exploratory analysis findings
