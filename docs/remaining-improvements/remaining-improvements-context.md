# Remaining Improvements Context & References

## Key Files

### Existing Code to Modify

| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/feature_builder.py](../src/feature_builder.py) | All feature group classes | Add `fg3a_rate`, `net_pts_std` to `compute_team_stats()`; add POM/SAG lookup in `MasseyFeatures`; add `QualityWinRateFeatures`; add momentum slope in `BoxScoreFeatures` |
| [src/model.py](../src/model.py) | LightGBM training + CV | Expose feature importances to stdout and run_history; add gender-split routing; add ensemble blend |
| [src/submitter.py](../src/submitter.py) | Inference + submission CSV | Route by gender when `use_gender_split`; blend models when `use_ensemble` |
| [optuna_tune.py](../optuna_tune.py) | Hyperparameter search | Add `min_split_gain` and `bagging_freq` to search space; increase to 300 trials |
| [configs/tuned-v2.yaml](../configs/tuned-v2.yaml) | Current best config | Add new feature flags |

### New Files to Create

| File | Purpose |
|------|---------|
| [configs/tuned-v3.yaml](../configs/tuned-v3.yaml) | Result of Phase 3 Optuna re-run with expanded search space |

### Reference Implementations

| File | Relevance |
|------|-----------|
| [src/feature_builder.py (MasseyFeatures)](../src/feature_builder.py) | Pattern for adding individual system lookups alongside consensus; pivot already built |
| [src/feature_builder.py (BoxScoreFeatures)](../src/feature_builder.py) | Pattern for adding stats to `compute_team_stats()` and threading them to `return_cols` |
| [src/model.py (train_model)](../src/model.py) | `final_model.feature_importances_` and `feature_cols` already available post-fit |

## Current Feature Set (34 features as of best run)

From `run_history.jsonl` note `"fresh-data-2026"` (Brier 0.1697):

```
gender, t1_seed, t2_seed, seed_diff,
massey_consensus_diff, massey_spread_diff,
fg_pct_diff, assist_rate_diff, to_ratio_diff, net_pts_diff,
fg3_pct_diff, ft_pct_diff, def_reb_diff, blk_diff, stl_diff, pf_diff,
off_eff_diff, def_eff_diff, net_eff_diff, fta_rate_diff,
late_fg_pct_diff, late_net_pts_diff, late_off_eff_diff, late_def_eff_diff, late_net_eff_diff,
tourney_appearances_diff, tourney_wins_diff, tourney_win_rate_diff, tourney_best_round_diff,
coach_win_rate_diff, win_rate_diff, wins_diff, sos_diff, conf_tourney_wins_diff
```

## Architecture Decisions

### Decision 1: Run H3 as an isolated ablation before bundling

- **Context**: The phase4→phase5 transition switched from POM/SAG/MAS → consensus+spread at the same time as adding fta_rate, late_off/def_eff, and conf_tourney features. Phase4 scored 0.1701, phase5 scored 0.1704 — the switch may have been net-negative before recency weights were removed.
- **Decision**: Run H3 (add POM/SAG back) alone with a `--note "ablation-h3-pom-sag"` run before combining with H4+H5.
- **Rationale**: Clean ablation prevents false attribution if the bundle is negative.
- **Alternatives Considered**: Bundle all three changes at once — faster but if the result is negative, hard to diagnose which feature is causing it.

### Decision 2: Exclude (not zero-fill) Massey features from Women's model in H6

- **Context**: Women's pairs currently have `massey_consensus_diff = 0`, `massey_spread_diff = 0` (constant). Zero-filling means the model still sees these features but learns their value is always 0.
- **Decision**: When `use_gender_split` is on, the Women's model's `feature_cols` is computed independently and excludes `massey_*`, `sos_diff`, and `coach_win_rate_diff`.
- **Rationale**: A constant feature can still split a tree (threshold near 0), but yields no information gain. Excluding it entirely reduces model complexity and focuses capacity on useful Women's signals.
- **Alternatives Considered**: Keep zero-filled features — simpler code but the model must learn to ignore constant columns.

### Decision 3: Log feature importances to run_history.jsonl

- **Context**: Currently there is no persistent record of which features are driving each model. Pruning decisions in H2 are made blind after each run.
- **Decision**: Serialize `dict(zip(feature_cols, final_model.feature_importances_.tolist()))` into `run_history.jsonl` as `"feature_importances"`.
- **Rationale**: Enables post-hoc analysis and comparison of importance distributions across runs without re-running.

### Decision 4: New config file for each Optuna re-tune

- **Context**: `tuned-v2.yaml` was produced by the second Optuna run. A third run (after pruning) should produce `tuned-v3.yaml`.
- **Decision**: Each Optuna run saves a new numbered config, preserving the old one.
- **Rationale**: Allows rollback and comparison without overwriting a known-good baseline.

## Fold-2 Variance Investigation

Fold-2 consistently scores higher than other folds:

| Run | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|-----|--------|--------|--------|--------|--------|
| phase4-optuna | 0.1698 | 0.1770 | 0.1669 | 0.1730 | 0.1637 |
| phase5-phase6-optuna-final | 0.1693 | 0.1765 | 0.1665 | 0.1734 | 0.1629 |
| fresh-data-2026 | 0.1696 | 0.1765 | 0.1662 | 0.1734 | 0.1628 |

The ~0.013 variance between fold-2 and fold-5 is structural. Investigation needed:
- Print season distribution per fold to identify whether fold-2 consistently contains specific seasons
- If fold-2 includes particularly upset-heavy seasons (e.g., 2018), the variance is irreducible
- Gender split (H6) would only help if fold-2 disproportionately contains Women's games

## Known Redundancy Clusters (for H2 pruning)

| Cluster | Features | Likely Prune Candidate |
|---------|----------|----------------------|
| Margin mean vs efficiency | `net_pts_diff`, `net_eff_diff` | Whichever has lower gain |
| Late-season margin | `late_net_pts_diff`, `late_net_eff_diff` | `late_net_pts_diff` (redundant with `late_net_eff_diff`) |
| Win record | `wins_diff`, `win_rate_diff` | `wins_diff` (rate is more normalized) |
| Weak defensive stats | `def_reb_diff`, `blk_diff`, `stl_diff`, `pf_diff` | Bottom 2–3 by gain |

## Dependencies

### Internal Dependencies

- `DataBundle["massey"]`: Already loaded; `pivot_table` by `SystemName` already done in `MasseyFeatures`. POM/SAG lookup is a simple `.get()` on the pivot columns.
- `DataBundle["m_seeds"]` / `DataBundle["w_seeds"]`: Already loaded for `SeedFeatures`. H7 quality win rate needs to join against these — no new data load required.
- `feature_matrix["T1TeamID"]`: Must remain in the matrix for gender routing in H6. Currently excluded from `feature_cols` via `_EXCLUDED` set in `train_model()`.

### External Dependencies

- `xgboost` (optional, Phase 6 variant): Add to `requirements.txt` only if LR ensemble is positive and XGBoost variant is attempted.

## Related Documentation

- [docs/EDA Results.md](EDA%20Results.md): Section 16 feature roadmap; Section 8 three-point reliance signal (−4% 3PA rate for winners vs losers)
- [docs/feature-expansion-v2/feature-expansion-v2-plan.md](feature-expansion-v2/feature-expansion-v2-plan.md): Previous expansion plan; target ≤ 0.165 was not reached
- [docs/next-round-improvements/next-round-improvements-plan.md](next-round-improvements/next-round-improvements-plan.md): Precursor plan for the current best configuration

## Open Questions

1. What seasons does fold-2 contain? Print `df.loc[val_idx, "Season"].value_counts()` per fold to determine if the variance is driven by specific anomalous seasons or is genuinely structural.
2. For H7 quality win rate — should "tourney-bound opponent" be defined using the seeded teams from `m_seeds` (only tournament qualifiers) or from the seeds file of the season being predicted (which may not exist for 2026 yet at feature-build time)? Use prior-season qualifier sets to avoid leakage.
3. Is there a `WMasseyOrdinals.csv` or any third-party Women's ranking system available in `data/`? If so, the zero-fill assumption for Women's Massey features should be reconsidered.
