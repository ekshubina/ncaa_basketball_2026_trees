# System Design: Baseline Tree-Model Pipeline

End-to-end pipeline that reads raw Kaggle CSVs, engineers features, trains a tree-based model (LightGBM) under a baseline YAML config, and writes a competition-ready submission — all triggered by a single `run_pipeline.py` command. Target: beat the seed-only Brier Score of **0.1930**.

---

## Requirements

1. **Single-command execution** — `python run_pipeline.py --config configs/baseline.yaml` runs the full pipeline with no additional setup.
2. **Leakage-free feature engineering** — all regular-season features use DayNum ≤ 132; Massey rankings snapshot at RankingDayNum = 133.
3. **Combined Men + Women submission** — one submission file covering both tournaments in the Kaggle `SSSS_lowerID_higherID` format.
4. **Reproducibility** — random seeds and all hyperparameters declared in the config; fully deterministic given the same data.
5. **CV-evaluated Brier Score** — 5-fold stratified cross-validation reported at runtime so progress past 0.1930 is immediately visible.
6. **Modular, extensible src/** — each pipeline stage is a standalone module so features and models can be swapped without rewriting orchestration.

---

## High-Level Architecture

```
configs/baseline.yaml
        │
        ▼
run_pipeline.py  (orchestrator)
        │
        ├──► src/data_loader.py      ──► in-memory DataBundle (dict of DataFrames)
        │
        ├──► src/feature_builder.py  ──► FeatureMatrix (team-pair × features)
        │         ├── SeedFeatures
        │         ├── MasseyFeatures
        │         ├── BoxScoreFeatures
        │         └── TourneyHistoryFeatures  (stub, enabled via config)
        │
        ├──► src/model.py            ──► trained LGBMClassifier + CV Brier score
        │         └── 5-fold StratifiedKFold CV → oof_predictions
        │
        └──► src/submitter.py        ──► outputs/submission_YYYYMMDD.csv
```

The orchestrator passes config values down to each module; modules are stateless callables that accept a `DataBundle` and a `config` dict and return their outputs.

---

## Components

### 1. `configs/baseline.yaml` — Pipeline Config

Declares all knobs in one place: data paths, feature flags, model hyperparameters, and CV settings. Feature groups are toggled with boolean flags (`use_massey: true`) so ablations require only a config change. Includes `random_seed`, `cv_folds`, and `submission_stage` (1 or 2).

### 2. `src/data_loader.py` — DataBundle Factory

Reads every required CSV once at startup using pandas and returns a typed `DataBundle` dict (keyed by logical name, e.g. `"m_detailed"`, `"massey"`, `"seeds"`). Enforces that Men's and Women's frames share a unified column schema where possible. No filtering happens here — raw data only.

### 3. `src/feature_builder.py` — Feature Engineering

Accepts a `DataBundle` and a target pair list (`SampleSubmission`), outputs a single `pd.DataFrame` of (pair_id, features, label). Contains four feature-group classes, each with a `transform(data, pairs) → DataFrame` interface:

- **SeedFeatures** — `seed_diff`, `t1_seed`, `t2_seed` (always enabled).
- **MasseyFeatures** — mean/std/min rank across all available systems at `RankingDayNum=133`; diff between the two teams.
- **BoxScoreFeatures** — per-team season averages (FG%, assist rate, turnover ratio, net points) from `DayNum ≤ 132`; diff columns for each pair.
- **TourneyHistoryFeatures** — 5-season rolling counts (wins, round-reached, upsets caused); enabled via `use_tourney_history` flag; detailed spec in [docs/tourney-history-features/tourney-history-features-plan.md](tourney-history-features/tourney-history-features-plan.md).

Features are always computed as `team1_stat - team2_stat` (lower ID minus higher ID) to match submission ordering.

### 4. `src/model.py` — Training & Evaluation

Wraps `lightgbm.LGBMClassifier` with hyperparameters pulled from config. Runs `StratifiedKFold(n_splits=5)` with stratification on `seed_bucket` (groups of 4 adjacent seeds) to ensure each fold sees all seed tiers. Reports per-fold and mean Brier Score to stdout. Returns the model trained on the full training set alongside out-of-fold predictions for diagnostics.

### 5. `src/submitter.py` — Submission Writer

Takes the trained model and the Stage 1 or Stage 2 `SampleSubmission` pair list, builds the same feature matrix as training (with `label=None`), predicts `P(team1 wins)`, clips to `[0.025, 0.975]` to avoid log-loss extremes, and writes `outputs/submission_YYYYMMDD.csv`.

### 6. `run_pipeline.py` — Orchestrator

Thin top-level script: parses `--config`, instantiates each module in order, logs timing for each stage, and exits with a non-zero code if CV Brier exceeds a configurable `warn_threshold`. No business logic lives here.

---

## Data Flow Detail

```
Raw CSVs (data/)
    │
    ▼  data_loader.py
DataBundle
    │
    ▼  feature_builder.py
FeatureMatrix [training pairs from MNCAATourneyCompactResults 2003–2025]
             + InferenceMatrix [all pairs from SampleSubmission]
    │
    ▼  model.py
LGBMClassifier (fit on FeatureMatrix)
CV Brier Score logged to stdout
    │
    ▼  submitter.py
outputs/submission_YYYYMMDD.csv
```

Training pairs are constructed symmetrically from historical tournament results: for each game, one row with `label=1` (winner team is team1) and one row with `label=0` (loser is team1), balanced automatically.

---

## Directory Layout (After Implementation)

```
ncaa_basketball_2026_trees/
├── configs/
│   └── baseline.yaml
├── src/
│   ├── data_loader.py
│   ├── feature_builder.py
│   ├── model.py
│   └── submitter.py
├── run_pipeline.py
├── outputs/              # git-ignored
│   └── submission_YYYYMMDD.csv
└── docs/
    └── system-design-baseline-pipeline.md  ← this file
```

---

## Further Considerations

1. **Feature leakage guard** — a unit test (or assertion in `feature_builder.py`) that verifies no regular-season rows with `DayNum > 132` or Massey rows with `RankingDayNum ≠ 133` enter the feature matrix.

2. **Separate vs. shared Men/Women model** — baseline uses one shared LightGBM with a `gender` binary feature; if Women's CV Brier diverges significantly, splitting into two models is a config-level toggle (`model.split_gender: false`).

3. **Caching intermediate outputs** — `feature_builder.py` can optionally write `outputs/feature_matrix_YYYYMMDD.parquet` to skip re-computation during hyperparameter tuning; enabled via `cache_features: true` in config.
