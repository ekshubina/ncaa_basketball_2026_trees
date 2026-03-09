# Baseline Improvements — Context & References

## Key Files

### Existing Code to Modify

| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/feature_builder.py](../../src/feature_builder.py) | All feature group classes + `build_features()` orchestrator | H1: extend `BoxScoreFeatures`; H2: extend `MasseyFeatures`; H3: add `CoachHistoryFeatures`; H4: add late-season form to `BoxScoreFeatures` |
| [src/model.py](../../src/model.py) | LightGBM CV training wrapper | H7: pass DataFrames instead of `.values` to `fit()`/`predict_proba()` |
| [configs/baseline.yaml](../../configs/baseline.yaml) | All hyperparams + feature flags | Add `use_late_season_form: true`; tune `tourney_history_window` |

### New Files to Create

None — all changes are modifications to existing files.

### Reference Implementations

| File | Relevance |
|------|-----------|
| [src/feature_builder.py](../../src/feature_builder.py) `MasseyFeatures` | Pattern for zero-filling Women's rows and building diff columns from Men's-only data |
| [src/feature_builder.py](../../src/feature_builder.py) `TourneyHistoryFeatures` | Pattern for aggregating historical records with a season window |
| [src/feature_builder.py](../../src/feature_builder.py) `BoxScoreFeatures.compute_team_stats()` | Pattern for win-side / lose-side aggregation from compact results |

## Architecture Decisions

### Decision 1: Extend BoxScoreFeatures rather than creating a new class
- **Context**: Late-season form and additional box-score stats are all derived from `m_detailed`/`w_detailed` — the same data source already used by `BoxScoreFeatures`
- **Decision**: Add late-season computation inside `BoxScoreFeatures.transform()` behind a `use_late_season_form` flag; add new stats inside `compute_team_stats()`
- **Rationale**: Avoids making two passes over the same DataFrame; keeps the leakage guard in one place
- **Alternatives Considered**: Separate `LateSeasonFeatures` class — cleaner separation but redundant data filtering

### Decision 2: CoachHistoryFeatures uses career stats across all programs
- **Context**: A coach may win at one program and then move to another (e.g., Bill Self at Illinois then Kansas)
- **Decision**: Aggregate all tournament records for a coach name across all seasons and programs in `m_tourney_compact`, then join to the current team's head coach
- **Rationale**: Captures true coaching pedigree; consistent with how `TourneyHistoryFeatures` aggregates team history
- **Alternatives Considered**: Only count wins at the current program — simpler but loses the cross-program signal

### Decision 3: POM/SAG/MAS pivot with zero-fill for missing systems
- **Context**: Not all seasons have all three systems at DayNum=133; early seasons (2003–2006) have fewer systems
- **Decision**: Merge system pivots with left join onto pairs; zero-fill NaN (same as existing `massey_mean` zero-fill for Women's)
- **Rationale**: Consistent with existing code conventions; prevents data leakage from dropping rows
- **Alternatives Considered**: Mean-impute from the aggregate signal already computed — adds complexity for marginal gain

## Dependencies

### Internal Dependencies

- `DataBundle["m_coaches"]`: `MTeamCoaches.csv` — already loaded in `data_loader.py`; schema: `Season, TeamID, FirstDayNum, LastDayNum, CoachName`
- `DataBundle["m_tourney_compact"]`: already loaded; schema: `Season, DayNum, WTeamID, LTeamID, WScore, LScore, WLoc, NumOT`
- `DataBundle["massey"]`: already loaded; columns `Season, RankingDayNum, SystemName, TeamID, OrdinalRank`
- `DataBundle["m_detailed"]` / `DataBundle["w_detailed"]`: already loaded with identical 34-column schema

### External Dependencies

No new packages required — all changes use `pandas` and `numpy` already in the venv.

## Data Facts

- **Massey system names confirmed**: `POM` (145,794 rows), `SAG` (130,371 rows), `MAS` (122,192 rows) — all present at `RankingDayNum == 133`
- **MTeamCoaches schema**: `Season, TeamID, FirstDayNum, LastDayNum, CoachName` — 13,898 rows; spans 1985–2026
- **Current feature count**: 17 columns (1 gender + 3 seed + 3 massey + 4 box score + 6 tourney history)
- **Post-improvement feature count**: ~26 (+ 6 box score + 3 massey system + 3 coach + 2 late-season)
- **Training set size**: 4,302 rows — overfitting risk if too many features added at once
- **Current CV Brier**: 0.1812 (Fold 3 is high outlier at 0.1968)

## Related Documentation

- [docs/EDA Results.md](../EDA%20Results.md): §8 (winner/loser box score diffs), §9 (correlation analysis), §10 (team efficiency), §11 (Massey systems), §12 (seed-only baseline)
- [docs/system-design-baseline-pipeline.md](../system-design-baseline-pipeline.md): full pipeline design and component contracts
- [docs/tourney-history-features/tourney-history-features-plan.md](../tourney-history-features/tourney-history-features-plan.md): prior feature group implementation reference

## Open Questions

1. **Late-season minimum games threshold**: Should teams with < 3 games in `DayNum >= 103` be zero-filled or use full-season stats as fallback? Recommend zero-fill (consistent with other missing-data handling) but worth configuring.
2. **`tourney_history_window` optimal value**: Empirical question — run pipeline at 3, 5, 10 and compare CV Brier before finalising.
3. **Overfitting check**: If post-Phase-2 CV Brier is worse than 0.1812, tighten regularisation (`min_child_samples: 30`, `n_estimators: 300`) before adding Phase 2 features.
