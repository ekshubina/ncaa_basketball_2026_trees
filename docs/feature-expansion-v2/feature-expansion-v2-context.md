# Feature Expansion V2 — Context & References

## Key Files

### Existing Code to Modify
| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/feature_builder.py](../../src/feature_builder.py) | All feature groups | Add `fta_rate` + late-season efficiency in `BoxScoreFeatures`; replace POM/SAG/MAS with consensus in `MasseyFeatures`; add new `ConferenceTourneyFeatures` class |
| [src/data_loader.py](../../src/data_loader.py) | CSV loader | Add `"m_conf_tourney"` key loading `MConferenceTourneyGames.csv` |
| [src/model.py](../../src/model.py) | LightGBM CV wrapper | Add optional `sample_weight` recency weighting in `train_and_evaluate()` |
| [configs/baseline.yaml](../../configs/baseline.yaml) | Hyperparams + feature flags | Add `use_conf_tourney: true`, `use_recency_weights: true`, `massey_top_n_systems: 0` |
| [optuna_tune.py](../../optuna_tune.py) | Optuna search | Free `max_depth` (4–8), `reg_alpha` (0.01–1.0), raise `n_estimators` ceiling to 800 |
| [run_pipeline.py](../../run_pipeline.py) | Orchestrator | Add feature importance printout after training |

### New Files to Create
| File | Purpose |
|------|---------|
| [configs/tuned-v2.yaml](../../configs/tuned-v2.yaml) | Best params from Phase 6 Optuna run (created by optuna_tune.py) |

### Reference Implementations
| File | Relevance |
|------|-----------|
| [src/feature_builder.py](../../src/feature_builder.py) `BoxScoreFeatures` | Pattern for late-season stat expansion and `compute_team_stats()` |
| [src/feature_builder.py](../../src/feature_builder.py) `MasseyFeatures` | Pattern to extend for consensus pivot |
| [src/feature_builder.py](../../src/feature_builder.py) `TourneyHistoryFeatures` | Pattern for new `ConferenceTourneyFeatures` class (season filter, Women's zero-fill, diff convention) |

## Architecture Decisions

### Decision 1: Conference tourney DayNum is confirmed safe
- **Context**: Concern was that conference finals might fall on DayNum ≥ 133, causing leakage.
- **Finding**: `MConferenceTourneyGames.csv` max DayNum = **132** across all 6,793 rows. Zero rows at 133+.
- **Decision**: No data needs to be excluded, but add `assert (filtered["DayNum"] <= 132).all()` as a defensive guard for future data releases (same pattern as `BoxScoreFeatures`).

### Decision 2: Massey consensus approach
- **Context**: Current features use only POM/SAG/MAS (3 of 181 systems). Changing to a full consensus removes the arbitrary system selection.
- **Options**: A) Replace all 3 with consensus+spread (2 features). B) Keep POM/SAG/MAS and *add* consensus (5 features). C) Replace with top-N by coverage.
- **Recommendation**: Start with Option A (replace) — reduces feature count, aligns with the principle of consensus > single systems. Fall back to B if Brier regresses.
- **Config control**: `massey_top_n_systems: 0` (0 = all systems, any positive int = top N by row count).

### Decision 3: Feature importance audit before final tune
- **Context**: Optuna tunes hyperparameters to the current feature set. Adding 6 new features (Phases 1–3) without pruning low-signal ones first risks overfitting the wider matrix.
- **Decision**: Explicit Phase 5 audit step before Phase 6 Optuna run.
- **Likely prune candidates** (from gain analysis + EDA): `blk_diff` (low EDA correlation), `pf_diff` (foul rates are noisy), `coach_ff_count_diff` (largely redundant with `tourney_final_four_count_diff`), `wins_diff` (overlaps `win_rate_diff`).

### Decision 4: Recency weighting formula
- **Context**: Need a weight scheme that up-weights recent seasons without extreme values.
- **Decision**: `w = 1.0 + 0.1 * (season - min_season)`. With 22 seasons (2003–2026), max weight = 3.2, min = 1.0. Linear and interpretable.
- **Alternative**: Exponential decay `w = exp(0.05 * (season - min_season))` — steeper but less stable. Try if linear doesn't help.

## Key Metrics

| State | CV Brier | Features | Training Rows |
|-------|----------|----------|---------------|
| phase4-optuna (current best) | 0.1701 | 33 | 8,604 |
| After Phase 1 (box score additions) | ~0.169 est. | 37 | 8,604 |
| After Phase 2 (Massey consensus) | ~0.168 est. | 35 | 8,604 |
| After Phase 3 (conf tourney) | ~0.167 est. | 37 | 8,604 |
| After Phase 5 (audit + prune) | ~0.167 est. | ~33–35 | 8,604 |
| After Phase 6 (Optuna re-tune) | ≤ 0.165 target | ~33–35 | 8,604 |

## Conference Tourney Data Profile
- **File**: `data/MConferenceTourneyGames.csv`
- **Rows**: 6,793
- **Columns**: Season, ConfAbbrev, DayNum, WTeamID, LTeamID
- **DayNum range**: 115–132 (max confirmed = 132)
- **DayNum ≥ 133**: 0 rows (zero leakage risk)
- **DayNum 130–132**: 1,589 rows (includes conference finals/championship games)

## Related Documentation
- [docs/EDA Results.md](../EDA%20Results.md): §8–11 for feature correlation analysis and Massey system coverage
- [docs/next-round-improvements/next-round-improvements-context.md](../next-round-improvements/next-round-improvements-context.md): prior decisions (symmetric pairs, calibration, SoS, GroupKFold experiments)
- [outputs/run_history.jsonl](../../outputs/run_history.jsonl): full run history with fold Brier scores

## Open Questions
1. **Women's conference tourney**: `WConferenceTourneyGames.csv` exists — should `ConferenceTourneyFeatures` also read it for Women's pairs? Would remove the Women's zero-fill need. Worth a quick check of the file schema.
2. **Massey consensus for Women's**: Still no Women's Massey data. SoS computed from `w_compact` win rates (as noted in prior context) remains an option if Women's model quality needs improving.
3. **SHAP vs `feature_importances_`**: SHAP gives more reliable importance scores but requires `pip install shap`. If shap is not in the venv, use `final_model._lgbm.feature_importances_` directly.
