# Next-Round Improvements — Context & References

## Key Files

### Existing Code to Modify

| File | Purpose | Changes Needed |
|------|---------|----------------|
| [run_pipeline.py](../../run_pipeline.py) | Pipeline orchestrator | Fix PosixPath crash (Phase 1); add symmetric pairs in `build_training_pairs()` (Phase 2) |
| [src/feature_builder.py](../../src/feature_builder.py) | All feature group classes + `build_features()` | Remove `massey_mean/std/min_diff` and `tourney_champion_count_diff`; add `SeasonWinRateFeatures`; add SoS feature; add PPP efficiency in `BoxScoreFeatures` |
| [src/model.py](../../src/model.py) | LightGBM CV training wrapper | Add isotonic calibration wrapper after final model fit (Phase 3) |
| [src/submitter.py](../../src/submitter.py) | Prediction and CSV writer | Use calibrated model's `predict_proba()` (Phase 3) |
| [configs/baseline.yaml](../../configs/baseline.yaml) | All hyperparams + feature flags | Reduce `min_child_samples` 30→15; add `use_win_rate: true` |

### New Files to Create

| File | Purpose |
|------|---------|
| [optuna_tune.py](../../optuna_tune.py) | Standalone hyperparameter search script (Phase 4) |
| [configs/tuned.yaml](../../configs/tuned.yaml) | Best params from Optuna search (Phase 4 output) |

### Reference Implementations

| File | Relevance |
|------|-----------|
| [src/feature_builder.py](../../src/feature_builder.py) `MasseyFeatures` | Pattern for per-team stat maps, Women's zero-fill, and diff column construction |
| [src/feature_builder.py](../../src/feature_builder.py) `BoxScoreFeatures.compute_team_stats()` | Pattern for win-side/lose-side aggregation from compact/detailed results |
| [src/feature_builder.py](../../src/feature_builder.py) `TourneyHistoryFeatures` | Pattern for configurable window + season-filtered aggregation |

## Architecture Decisions

### Decision 1: Drop massey_mean/std/min — keep only POM/SAG/MAS
- **Context**: `massey_mean_diff` uses all ranking systems equally weighted; POM alone has 3× higher gain (551 vs 173). `massey_std_diff` and `massey_min_diff` capture cross-system variance, made redundant once POM/SAG/MAS are explicit features.
- **Decision**: Remove all three aggregate Massey features; retain only `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff`.
- **Experiment result**: Dropping `massey_mean_diff` alone: 0.1782 → 0.1778

### Decision 2: Keep StratifiedKFold (do not switch to GroupKFold)
- **Context**: Season-aware GroupKFold was proposed to better simulate "train on past, predict future".
- **Decision**: Keep StratifiedKFold on `seed_bucket`.
- **Experiment result**: GroupKFold 0.1789 ± 0.0050 vs StratifiedKFold 0.1782 ± 0.0067. GroupKFold assigns 8 seasons/fold, creating artificially easy/hard folds based on historical era, not prediction quality.

### Decision 3: Keep combined Men's/Women's model
- **Context**: Women's games are more predictable (larger margins, 0.1616 Women's-only Brier); separate models were proposed.
- **Decision**: Keep combined model.
- **Experiment result**: Men's-only collapses to 0.2040 (insufficient data: 2,585 rows, 31 features). Weighted combined Brier = 0.1871 — far worse than the single model at 0.1782. Women's data acts as beneficial regularizer for Men's model.

### Decision 4: SoS inside SeasonWinRateFeatures (not a standalone class)
- **Context**: Strength of Schedule requires knowing each team's opponent IDs (from `m_compact`) AND their Massey ranks (already loaded). Two data sources, one feature.
- **Decision**: Build SoS inside `SeasonWinRateFeatures` since it shares the schedule construction step.
- **Rationale**: Avoids two passes over `m_compact` for schedule data; consistent with `BoxScoreFeatures` computing both full-season and late-season in one pass.

### Decision 5: Isotonic calibration on full training set (cv='prefit')
- **Context**: LightGBM's raw probabilities are overconfident. `CalibratedClassifierCV` with `cv='prefit'` fits the isotonic regressor on the full training set after the final model is already trained.
- **Decision**: Use `cv='prefit'` rather than cross-validated calibration.
- **Rationale**: Avoids data leakage from calibrating on the same folds used for LightGBM evaluation. The calibrator has low VC dimension (isotonic regression = step function) so overfitting risk is minimal even on 4,000–8,000 rows.

### Decision 6: Symmetric pairs in training only
- **Context**: Canonical T1<T2 ordering is required for submission IDs. Symmetric pairs for training would have T2<T1 rows.
- **Decision**: Mirror rows only in `build_training_pairs()`; the submission pipeline (`submitter.py`) is not affected.
- **Rationale**: The model never sees raw TeamIDs — only feature diffs — so mirroring simply flips the sign of all diff features and the label. This doubles training rows to ~8,600 and enforces exact 50/50 class balance.

## Dependencies

### Internal Dependencies
- `DataBundle["m_compact"]` / `DataBundle["w_compact"]`: already loaded; columns `Season, DayNum, WTeamID, LTeamID, WScore, LScore`. Used for `SeasonWinRateFeatures` and SoS.
- `DataBundle["massey"]`: already loaded; `RankingDayNum == 133` slice used for SoS opponent rankings.
- `DataBundle["m_detailed"]` / `DataBundle["w_detailed"]`: already loaded; used for new PPP efficiency stats in `BoxScoreFeatures`.

### External Dependencies
- `optuna` ≥ 3.0 — required for Phase 4 only. Install: `pip install optuna`.
- `sklearn.calibration.CalibratedClassifierCV` — already available via scikit-learn ≥ 1.4.

## Key Metrics

| State | CV Brier | Features | Training Rows |
|-------|----------|----------|---------------|
| Current (baseline-improvements complete) | 0.1782 ± 0.0067 | 31 | 4,302 |
| After Phase 1 (cleanup) | ~0.175 est. | ~28 | 4,302 |
| After Phase 2 (new features + symmetric pairs) | ~0.172 est. | ~33 | ~8,600 |
| After Phase 3 (calibration) | ~0.170 est. | 33 | ~8,600 |
| After Phase 4 (Optuna) | ≤ 0.168 target | 33 | ~8,600 |

## Related Documentation

- [docs/EDA Results.md](../EDA%20Results.md): §8–12 (feature correlation analysis, Massey system comparison, efficiency metrics)
- [docs/baseline-improvements/baseline-improvements-plan.md](../baseline-improvements/baseline-improvements-plan.md): completed prior phase (all tasks ✅)
- [docs/baseline-improvements/baseline-improvements-tasks.md](../baseline-improvements/baseline-improvements-tasks.md): all tasks marked complete

## Open Questions

1. **SoS for Women's**: No Massey data for Women's. Fallback: compute SoS from win rates of opponents (using `w_compact`) instead of Massey ranks. Worth trying if PPP + win rate provide enough signal for Women's.
2. **PPP offensive vs. defensive rebound access**: `WOR`/`LOR` (offensive rebounds) are available in `m_detailed` and `w_detailed` — use `WFGA - WOR + WTO + 0.44*WFTA` for possessions.
3. **Optuna parallelization**: The dataset is small enough that `n_jobs=1` per trial but `n_trials=100` finishes in ~15 min. Use `study.optimize(n_jobs=1)` to avoid LightGBM thread contention.
