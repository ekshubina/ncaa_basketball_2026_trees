# Feature Expansion V2 Implementation Plan

## Overview
Extend the current best CV Brier of **0.1701** (phase4-optuna, tuned.yaml) toward a target of ≤ 0.165 through five ordered phases: cheap feature additions, Massey consensus expansion, a new conference tournament feature, season recency weighting, and finally a re-tuned Optuna search over the enlarged feature set. A dedicated feature importance audit gate sits between Phase 3 and the final re-tune to prune noise before optimising.

## Goals
1. Reduce CV Brier from 0.1701 to ≤ 0.165
2. Add meaningful new signal sources (conference tourney momentum, Massey consensus)
3. Eliminate redundant/near-zero features before re-tuning to avoid overfitting a wider model
4. Keep all leakage guards intact and extend the assert pattern to any new data source

## Non-Goals
- Changing the canonical T1 < T2 pair ordering or symmetric-pairs logic
- Switching away from LightGBM or StratifiedKFold
- Building separate Men's/Women's models (Decision 3 is settled)
- Adding external data sources not already in `data/`

## Implementation Steps

### Phase 1 — Cheap feature additions (BoxScoreFeatures)
1. In `compute_team_stats()` in [src/feature_builder.py](../../src/feature_builder.py), add `fta_rate = FTA / FGA` (free throw aggression) to the aggregation block alongside existing `fg_pct`, `ft_pct` etc.
2. In the late-season form block of `BoxScoreFeatures.transform()`, extend the `stat, alias` loop to include `("off_eff", "late_off_eff")`, `("def_eff", "late_def_eff")`, `("net_eff", "late_net_eff")` — these are already computed in full-season stats and just need forwarding.
3. Append `"late_off_eff_diff"`, `"late_def_eff_diff"`, `"late_net_eff_diff"`, `"fta_rate_diff"` to `return_cols`. No new config flags needed; both additions live under the existing `use_box_score` toggle.
4. Run pipeline with `configs/tuned.yaml --note "phase5-phase1-box"` to verify Brier moves.

### Phase 2 — Massey consensus rank (all systems)
1. In `MasseyFeatures.transform()` in [src/feature_builder.py](../../src/feature_builder.py), replace the POM/SAG/MAS pivot with a full pivot across all systems present at `RankingDayNum == 133` for the season.
2. Compute `massey_consensus` = median rank per team across all systems, and `massey_spread` = std of ranks per team across all systems.
3. Replace `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff` with `massey_consensus_diff` and `massey_spread_diff` (or keep POM/SAG/MAS alongside the new consensus — experiment to see which is better).
4. Add optional config key `massey_top_n_systems` to [configs/baseline.yaml](../../configs/baseline.yaml) (default: 0 = use all) to allow comparison runs.
5. Run pipeline with `--note "phase5-phase2-massey"`.

### Phase 3 — Conference tournament feature
1. Add `"m_conf_tourney"` key to `load_data()` in [src/data_loader.py](../../src/data_loader.py), reading `MConferenceTourneyGames.csv`.
2. Create `ConferenceTourneyFeatures` class in [src/feature_builder.py](../../src/feature_builder.py) with `transform(data, pairs, season)`:
   - Filter to `Season == season` and `DayNum <= 132` (confirmed safe: file max is 132, but assert anyway for future-proofing).
   - Compute per-team: `conf_tourney_wins` (total wins in conference tournament that season), `conf_champion` (bool: won exactly the last game, i.e. maximum DayNum win).
   - Return `conf_tourney_wins_diff` and `conf_champion_diff`.
   - Zero-fill Women's rows (no Women's conference tourney file available).
3. Register the class in `build_features()` behind a `use_conf_tourney: true` flag in [configs/baseline.yaml](../../configs/baseline.yaml).
4. Run pipeline with `--note "phase5-phase3-conf"`.

### Phase 4 — Season recency weighting
1. In `train_and_evaluate()` in [src/model.py](../../src/model.py), compute `sample_weight = 1.0 + 0.1 * (Season - Season.min())` from `df["Season"]`.
2. Pass `sample_weight=sample_weight[train_idx]` to both `fold_model.fit()` (inside CV loop) and `final_model.fit()`.
3. Add `use_recency_weights: true` flag to [configs/baseline.yaml](../../configs/baseline.yaml); guard the weight computation behind it.
4. Run pipeline with `--note "phase5-phase4-weights"`.

### Phase 5 — Feature importance audit and pruning
1. After Phases 1–4 are complete, add a short print block in [run_pipeline.py](../../run_pipeline.py) (or a standalone script) that prints LightGBM `feature_importances_` (gain) sorted descending.
2. Identify features with gain < 1% of the top-feature gain. Likely candidates based on EDA: `blk_diff`, `pf_diff`, `coach_ff_count_diff`, `wins_diff` (correlated with `win_rate_diff`).
3. Remove confirmed low-importance features by dropping their columns from `return_cols` in their respective feature class (do not delete the compute logic — just exclude from the returned DataFrame).
4. Record pruned features in a run note and verify Brier does not regress after removal.

### Phase 6 — Expand Optuna search space and re-tune
1. In [optuna_tune.py](../../optuna_tune.py), convert `max_depth=6` (hardcoded) to `trial.suggest_int("max_depth", 4, 8)`.
2. Convert `reg_alpha=0.1` (hardcoded) to `trial.suggest_float("reg_alpha", 0.01, 1.0, log=True)`.
3. Increase `n_estimators` upper bound from 600 to 800.
4. Run: `python optuna_tune.py --config configs/baseline.yaml --n-trials 150 --output configs/tuned-v2.yaml`
5. Run pipeline with `configs/tuned-v2.yaml --note "phase5-phase6-optuna"` and record final Brier.

## Success Criteria
1. CV Brier ≤ 0.168 after Phase 1–3 combined
2. CV Brier ≤ 0.165 after Phase 6
3. All leakage guard asserts pass for new features
4. Feature importance audit documents any pruned features before the final Optuna run
5. Fold-to-fold Brier variance (max − min) decreases from the current 0.013

## Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Massey consensus adds many correlated features | Medium | Keep `massey_top_n_systems` config to cap; compare with POM/SAG/MAS baseline |
| Conference tourney `DayNum` expands in future data releases | Low | Assert `DayNum <= 132` in `ConferenceTourneyFeatures` (current max = 132, confirmed) |
| Recency weighting interacts badly with isotonic calibration | Medium | Run Phase 4 as A/B against Phase 3 baseline before committing |
| Wider Optuna search space increases compute | Low | 150 trials × ~12 s/trial ≈ 30 min; acceptable |
| Feature pruning removes genuinely useful features | Medium | Never prune more than one feature at a time; verify Brier after each removal |
