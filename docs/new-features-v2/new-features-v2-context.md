# New Features V2 — Context & References

## Key Files

### Existing Code to Modify

| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/feature_builder.py](../../src/feature_builder.py) | All feature group classes + `build_features()` | Add `EloFeatures`, `PythagoreanFeatures`, `SeedMatchupFeatures`; register each in `build_features()` |
| [src/model.py](../../src/model.py) | LightGBM CV training + ensemble | Add CatBoostClassifier training in CV loop; collect OOF predictions; blend with LightGBM + LR |
| [src/submitter.py](../../src/submitter.py) | Inference + submission CSV | Apply three-model blend weights at inference when `use_catboost_blend` enabled |
| [configs/baseline.yaml](../../configs/baseline.yaml) | Feature flags + hyperparams | Add `use_elo`, `use_pythagorean`, `use_seed_matchup`, `use_catboost_blend` flags |
| [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml) | Current best config | Add new feature flags for ablation runs |
| [requirements.txt](../../requirements.txt) | Python dependencies | Add `catboost` |

### New Files to Create

| File | Purpose |
|------|---------|
| [configs/tuned-v6.yaml](../../configs/tuned-v6.yaml) | Best params from Optuna Phase 5 re-run with all new features |

### Reference Implementations

| File | Relevance |
|------|-----------|
| [src/feature_builder.py `SeasonWinRateFeatures`](../../src/feature_builder.py) | Pattern for per-team stat aggregation from `m_compact`/`w_compact` with gender routing |
| [src/feature_builder.py `TourneyHistoryFeatures`](../../src/feature_builder.py) | Pattern for strict `Season < S` historical lookups; NaN fill with 0 |
| [src/feature_builder.py `SeedFeatures`](../../src/feature_builder.py) | Pattern for seed-keyed lookups from `m_seeds`/`w_seeds` |
| [src/model.py `train_model()`](../../src/model.py) | Existing LightGBM + LR ensemble CV loop; add CatBoost here |
| [src/submitter.py](../../src/submitter.py) | Existing two-model blend at inference; extend to three |

## DataBundle Keys Used by New Features

| Feature Class | DataBundle Keys | Notes |
|--------------|-----------------|-------|
| `EloFeatures` | `m_compact`, `w_compact` | Filter `DayNum ≤ 132`; sorted by `DayNum` within season |
| `PythagoreanFeatures` | `m_compact`, `w_compact` | Filter `DayNum ≤ 132`; aggregate totals |
| `SeedMatchupFeatures` | `m_tourney_compact`, `w_tourney_compact`, `m_seeds`, `w_seeds` | Filter `Season < S`; build lookup at transform time |

## Architecture Decisions

### Decision 1: Elo resets each season (no carry-forward)
- **Context**: Elo can optionally persist across seasons with a decay factor (regress toward 1500 by ~30% each offseason). Carry-forward better reflects long-term team quality trends.
- **Decision**: Reset all teams to 1500 at the start of each season.
- **Rationale**: Simpler implementation; avoids compounding error from early seasons with sparse data; consistent with the codebase's per-season feature computation model.
- **Alternatives Considered**: Season-to-season decay (e.g., `new_elo = 0.7 * end_elo + 0.3 * 1500`) — deferred, can be added as a flag later.

### Decision 2: Pythagorean run as isolated ablation before bundling
- **Context**: `net_eff_diff`, `off_eff_diff`, `def_eff_diff` already capture per-possession scoring efficiency; Pythagorean expectation (`PF^11.5 / (PF^11.5 + PA^11.5)`) may be redundant.
- **Decision**: Run Phase 2 as a standalone ablation against `tuned-v5.yaml`. Only include in final bundle if CV Brier improves.
- **Rationale**: Same ablation discipline used in prior rounds (`h2-pruned`, `ablation-h3-pom-sag`).

### Decision 3: SeedMatchup uses Women's data when available, falls back to Men's
- **Context**: Women's tournament history is available from `w_tourney_compact` + `w_seeds`. However, early seasons have few Women's games per seed matchup, making estimates noisy.
- **Decision**: Build separate Men's and Women's lookup tables. For Women's pairs, prefer Women's table; fall back to Men's table if the matchup count is below a threshold (e.g., fewer than 3 historical games). Default fill: 0.5 (no information).

### Decision 4: CatBoost blend uses same architecture as existing LR ensemble
- **Context**: The current model already blends LightGBM with a LogisticRegression trained on OOF predictions. CatBoost adds a third model with genuinely different inductive bias (symmetric trees, ordered boosting).
- **Decision**: Train CatBoost inside the same CV loop, collect OOF predictions, blend three models at fixed weights in `submitter.py`. Blend weight is a new config param (`catboost_weight`).
- **Rationale**: Reuses existing OOF infrastructure; no new CV complexity. CatBoost `iterations=300`, `depth=4` is fast enough.

### Decision 5: Margin-adjusted Elo K-factor
- **Context**: Standard Elo uses a fixed K (e.g., 20). Margin-adjusted Elo multiplies K by `ln(|margin| + 1)` (capped equivalent to ~20 pts) to reward dominant wins more.
- **Decision**: Use `K_eff = K_base * ln(min(margin, 20) + 1)` where `K_base = 20`.
- **Rationale**: Standard for basketball Elo (FiveThirtyEight model uses similar approach); naturally de-weights narrow wins.

## Current Feature Set (34 features, best run 0.1686)

```
gender, t1_seed, t2_seed, seed_diff,
massey_consensus_diff, massey_spread_diff,
fg_pct_diff, assist_rate_diff (disabled), to_ratio_diff, net_pts_diff,
fg3_pct_diff, ft_pct_diff, def_reb_diff, blk_diff, stl_diff, pf_diff,
off_eff_diff, def_eff_diff, net_eff_diff, fta_rate_diff,
late_fg_pct_diff, late_net_pts_diff (disabled), late_off_eff_diff, late_def_eff_diff, late_net_eff_diff,
tourney_appearances_diff, tourney_wins_diff, tourney_win_rate_diff, tourney_best_round_diff,
coach_win_rate_diff, win_rate_diff, wins_diff, sos_diff,
conf_tourney_wins_diff (disabled)
```

New features to add: `t1_elo_diff`, `t1_elo_winrate_diff`, `pyth_exp_diff` (if ablation passes), `seed_matchup_hist_rate`

## Dependencies

### New External Dependencies
- `catboost` ≥ 1.2 — `pip install catboost`

### Internal Dependencies
- `DataBundle["m_compact"]` columns: `Season, DayNum, WTeamID, WScore, LTeamID, LScore, WLoc, NumOT`
- `DataBundle["m_tourney_compact"]` columns: same schema as `m_compact`
- `DataBundle["m_seeds"]` columns: `Season, Seed, TeamID` (Seed is string like "W01", "X12")

## Related Documentation
- [docs/remaining-improvements/remaining-improvements-context.md](../remaining-improvements/remaining-improvements-context.md): Prior feature decisions and fold-2 variance analysis
- [docs/EDA Results.md](../EDA%20Results.md): Seed win-rate distributions and tournament margin stats
- [docs/Overview.md](../Overview.md): Competition metric and submission format
