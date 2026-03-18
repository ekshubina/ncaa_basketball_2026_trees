# Next-Round Improvements Implementation Plan

## Overview

The pipeline currently achieves a CV Brier score of **0.1782** (31 features, 4,302 training rows), beating the seed-only baseline (0.1930) by 7.7% relative. This plan targets **CV Brier ≤ 0.170** through four phases: quick cleanups, new high-signal features, isotonic probability calibration, and hyperparameter tuning with Optuna. Three candidate changes were benchmarked and rejected before planning: season-aware GroupKFold CV (no improvement), split Men's/Women's models (Men's collapses to 0.204 without Women's data), and keeping `massey_mean_diff` (dropping it marginally improves Brier to 0.1778).

## Goals

1. Remove two low-signal / noisy features (`massey_mean_diff`, `tourney_champion_count_diff`) confirmed by importance analysis
2. Fix the PosixPath crash that corrupts run history after every pipeline run
3. Add three new high-signal feature groups: season win rate, strength of schedule, points-per-possession efficiency
4. Add symmetric training pairs to double training data and remove TeamID-ordering bias
5. Apply isotonic probability calibration to reduce overconfidence in LightGBM outputs
6. Tune hyperparameters on the final feature set with Optuna

## Non-Goals

- Season-aware GroupKFold CV — benchmarked, no improvement, adds fold instability
- Split Men's/Women's models — benchmarked, Men's-only Brier collapses to 0.204
- Any changes to submission format, pair-building canonical ordering, or leakage guards
- External data sources not already in `data/`

## Decisions Made (Backed by Experiments)

| Consideration | Result | Decision |
|---------------|--------|----------|
| GroupKFold (groups=Season) | 0.1789 ± 0.0050 vs 0.1782 ± 0.0067 | ❌ Keep StratifiedKFold |
| Drop `massey_mean_diff` | 0.1778 without vs 0.1782 with | ✅ Drop it |
| Split Men's/Women's models | Combined 0.1871 vs single 0.1782 | ❌ Keep combined model |

## Implementation Steps

### Phase 1 — Quick Fixes & Cleanup

1. In [run_pipeline.py](../../run_pipeline.py), fix the `PosixPath` JSON serialization crash: change `"submission_file": submission_file` → `"submission_file": str(submission_file)`. Pipeline currently exits with code 1 and fails to write run history after every successful submission.

2. In [configs/baseline.yaml](../../configs/baseline.yaml), reduce `min_child_samples: 30` → `15`. With ~700 training rows per fold, 30 is over-regularizing — too few nodes can be split.

3. In [src/feature_builder.py](../../src/feature_builder.py) `TourneyHistoryFeatures`, remove `tourney_champion_count_diff` from the return columns and all intermediate calculations. Feature importance gain = 54 (lowest in the set).

4. In [src/feature_builder.py](../../src/feature_builder.py) `MasseyFeatures`, remove `massey_mean_diff`, `massey_std_diff`, `massey_min_diff` aggregate stats (mean/std/min across all systems). Retain only the three individual system diffs (`massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff`). Ablation confirmed: removing `massey_mean_diff` improves Brier from 0.1782 → 0.1778; `massey_std_diff` and `massey_min_diff` are similarly redundant given POM/SAG/MAS are now explicit.

### Phase 2 — New Features

5. Add `SeasonWinRateFeatures` class in [src/feature_builder.py](../../src/feature_builder.py). Source: `data["m_compact"]` and `data["w_compact"]` (available back to 1985, no gaps). Compute per-team: `win_rate = wins / games_played`, `wins`, `losses`. Return diffs: `win_rate_diff`, `wins_diff`. Register under a new `use_win_rate` flag in [configs/baseline.yaml](../../configs/baseline.yaml). This fills the signal gap for pre-2003 seasons that have no box-score data.

6. Add **Strength of Schedule (SoS)** as a feature inside `SeasonWinRateFeatures` (or a standalone `SoSFeatures` class). For Men's, compute the average Massey ordinal rank of each team's regular-season opponents at `RankingDayNum == 133`. Return `sos_diff`. Zero-fill Women's pairs (Massey covers Men's only). This is the single largest missing signal — a 28-win mid-major team vs. a 24-win Power-5 team cannot be distinguished without SoS.

7. Add **Points-Per-Possession (PPP) efficiency** inside `BoxScoreFeatures.transform()` in [src/feature_builder.py](../../src/feature_builder.py). Construct from detailed results already loaded: `possessions ≈ FGA − OffReb + TO + 0.44 * FTA`. Compute offensive efficiency (`OE = points / possessions`) and defensive efficiency (`DE = opp_points / opp_possessions`) per team. Return `off_eff_diff`, `def_eff_diff`, `net_eff_diff`. Guard under `use_box_score` (no new config flag needed).

8. Add **symmetric training pairs** in [run_pipeline.py](../../run_pipeline.py) `build_training_pairs()`. For each canonical pair `(T1<T2, label)`, also append the mirror row `(T2, T1, 1-label)`. This doubles training data to ~8,600 rows, guarantees exactly 50/50 class balance, and eliminates the TeamID minor-ID win bias (currently 51.4% / 48.6%).

### Phase 3 — Calibration

9. After final model training in [src/model.py](../../src/model.py), wrap the final model in `CalibratedClassifierCV(estimator=final_model, method='isotonic', cv='prefit')`. Use the full training set to fit the calibrator. This post-hoc step shrinks overconfident probabilities toward 0.5, directly reducing the Brier score's mean squared error term. Update [src/submitter.py](../../src/submitter.py) to call `calibrated_model.predict_proba()` instead of `model.predict_proba()`.

### Phase 4 — Hyperparameter Optimization

10. Add an `optuna_tune.py` script that runs Optuna (50–100 trials) over the Phase 1–3 feature set. Search space: `num_leaves` [15–63], `learning_rate` [0.01–0.1], `min_child_samples` [5–30], `n_estimators` [100–600], `subsample` [0.6–1.0], `colsample_bytree` [0.6–1.0], `reg_lambda` [0.1–5.0]. Objective: mean CV Brier on 5-fold StratifiedKFold. Write best params back to a new `configs/tuned.yaml`. Do not modify `configs/baseline.yaml`.

## Success Criteria

1. CV Brier ≤ 0.175 after Phase 1 (cleanup alone should improve ~0.002 from dropping noisy features + reducing over-regularization)
2. CV Brier ≤ 0.172 after Phase 2 (new features)
3. CV Brier ≤ 0.170 after Phase 3 + 4 (calibration + tuning)
4. No leakage guard assertions fire at any stage
5. `run_pipeline.py` exits cleanly with code 0 and writes run history correctly
6. Feature matrix grows from 31 → ~35 columns after Phase 2

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| SoS requires joining Massey opponent rankings — complex join | Medium | Pre-build opponent schedule from `m_compact`, then left-join Massey ranks; zero-fill teams with no Massey coverage |
| Symmetric pairs break the canonical T1<T2 ordering invariant for training | Low | Mirror rows in training only — submission pairs remain canonical T1<T2 throughout; assert in `build_training_pairs` |
| Isotonic calibration overfits on small training set | Low | Use `cv='prefit'` (fits calibrator on full training data); validate that calibrated Brier on held-out fold is lower |
| Optuna time budget on 8,600-row dataset | Low | 100 trials completes in <30 minutes with LightGBM; use `n_jobs=-1` |
| Dropping massey aggregates removes coverage for teams POM/SAG/MAS don't rank | Low | Early seasons (pre-2003) already zero-fill for all Massey features; no change in behavior |
