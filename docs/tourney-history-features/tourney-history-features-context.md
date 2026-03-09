# Tourney History Features — Context & References

## Key Files

### Existing Code to Modify
| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/feature_builder.py](../../src/feature_builder.py) | All feature classes and build orchestration | Add `TourneyHistoryFeatures`, `CoachHistoryFeatures`; wire into `build_features()` and `_build_inference_features()` |
| [configs/baseline.yaml](../../configs/baseline.yaml) | Pipeline config | Add `use_tourney_history`, `tourney_history_window`, `use_coach_history` flags |

### New Files to Create
None — all new logic goes into the existing `feature_builder.py`.

### Reference Implementations
| File | Relevance |
|------|-----------|
| [src/feature_builder.py — `BoxScoreFeatures`](../../src/feature_builder.py) | Pattern to follow: class with `.build(data_bundle, gender)` returning `(Season, T1_id, T2_id, label, *diff_cols)` |
| [src/feature_builder.py — `_build_inference_features()`](../../src/feature_builder.py) | Shows how to add inference-time computation of new features using `latest_season` as proxy |

---

## Source Data

### `MNCAATourneyCompactResults` / `WNCAATourneyCompactResults`
```
Season, DayNum, WTeamID, WScore, LTeamID, LScore, WLoc, NumOT
```
- Primary source for wins, games played, and round derivation
- Round can be derived from wins per season: 0 wins = R1 loss, 1 = R2 loss, …, 6 = Champion

### `MNCAATourneySeeds` / `WNCAATourneySeeds`
```
Season, Seed, TeamID
```
- Used to determine tournament appearances (presence = team was seeded = appeared)

### `MTeamCoaches`
```
Season, TeamID, FirstDayNum, LastDayNum, CoachName
```
- One row per coach stint; a team can have multiple rows in one season (mid-season change)
- Tournament-time coach = row with highest `LastDayNum` for that `(Season, TeamID)` pair
- `CoachName` is snake_case, consistent across seasons within the Kaggle dataset
- **Women's equivalent does not exist** — `CoachHistoryFeatures` is Men's only

### `MNCAATourneySlots` (reference only)
```
Season, Slot, StrongSeed, WeakSeed
```
- Slot format: `R{round}{region}{game}` — e.g. `R1W1` (Round 1), `R6W1` (Championship)
- Not needed for implementation; round is derived from win counts instead

---

## Architecture Decisions

### Decision 1: Derive round from win count, not Slots table
- **Context**: Two ways to know how far a team went — join to `MNCAATourneySlots` or count wins
- **Decision**: Count wins per team per season from `CompactResults`
- **Rationale**: Simpler, no join needed, works for both M and W with the same code. Win count maps cleanly: 0=R1 exit, 1=R2, 2=S16, 3=E8, 4=FF, 5=Runner-up, 6=Champion
- **Alternatives Considered**: Joining `Slots` — more complex, slot naming changed across eras

### Decision 2: Per-matchup season filter, not global precompute
- **Context**: Could precompute a "career stats" lookup once and filter per row, or rebuild the lookup for each unique season S
- **Decision**: Pre-compute per-season stats globally, then for each matchup filter to `prior_seasons = range(S - window, S)` and sum
- **Rationale**: Efficient and explicit — the filter is clearly in the code, making leakage easy to audit. Group the matchups by season and vectorize the windowed sum using pandas groupby

### Decision 3: Coach proxy for inference (2026)
- **Context**: `MTeamCoaches` may not have 2026 entries yet
- **Decision**: Use season 2025's coach for each team as the 2026 proxy
- **Rationale**: Most coaches don't change between seasons; this is the same pattern used for seeds and box scores in `_build_inference_features()`

### Decision 4: Window = 5 seasons, configurable
- **Context**: How many seasons of history to include
- **Decision**: Default 5, exposed as `tourney_history_window` in config
- **Rationale**: 5 seasons captures a coaching era without diluting with very old data; easy to experiment with

---

## Dependencies

### Internal Dependencies
- `DataBundle`: dict of DataFrames from `data_loader.load()` — already contains all needed tables
- `_tourney_matchups()`: existing helper in `feature_builder.py` — reuse directly
- `build_features()` join pattern: `set_index(["Season", "T1_id", "T2_id"])` + `join(how="left")` — follow exactly

### External Dependencies
No new packages required — pandas and numpy already used.

---

## Leakage Audit Checklist
- [ ] `TourneyHistoryFeatures.build()`: for each matchup row with `Season=S`, history is filtered to `prior_season < S` ✓
- [ ] `CoachHistoryFeatures.build()`: coach stats accumulated from seasons `< S` only ✓
- [ ] Inference (2026): no guard needed — 2026 tournament results don't exist in `CompactResults`
- [ ] Inference coach proxy: uses 2025 coach record through 2025 — safe ✓

---

## Open Questions
1. Does `MTeamCoaches` cover all seasons through 2025, or only up to 2024? Worth checking `MTeamCoaches["Season"].max()` before assuming 2025 coach is available.
2. Should `final_four_count` include the championship game appearance, or only the semi-final round? Current plan: round ≥ 4 (4 = Elite 8+) — may want to tighten to round ≥ 5.
