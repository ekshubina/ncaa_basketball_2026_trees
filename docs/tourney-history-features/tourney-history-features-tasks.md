# Tourney History Features — Task Checklist

## Summary
- **Dependencies**: None — all required data tables already loaded by `data_loader.py`
- **Cache**: Must delete `outputs/cache/*.parquet` before running after changes

---

## Phase 1: `TourneyHistoryFeatures` class

- [x] **Pre-compute per-team-season stats** — From `{prefix}NCAATourneyCompactResults`, build a DataFrame: `(Season, TeamID) → {wins, games_played, round_reached}` where `round_reached` = number of wins (0–6) in that season
- [x] **Pre-compute appearances** — From `{prefix}NCAATourneySeeds`, build a set of `(Season, TeamID)` that appeared in the tournament (for teams that lost R1 with 0 wins, they still appeared)
- [x] **Implement windowed aggregation** — For each matchup `(S, T1, T2)`, sum stats for `prior_season ∈ [S - window, S - 1]`. Leakage check: filter is strictly `< S`
- [x] **Compute 6 diff features per matchup** — `tourney_appearances_diff`, `tourney_wins_diff`, `tourney_win_rate_diff`, `best_round_diff`, `final_four_count_diff`, `champion_count_diff`. All as T1 − T2
- [x] **Return standard DataFrame** — `(Season, T1_id, T2_id, label, *diff_cols)` matching existing class pattern in [src/feature_builder.py](../../src/feature_builder.py)

## Phase 2: `CoachHistoryFeatures` class (Men's only)

- [x] **Build tournament-time coach lookup** — From `MTeamCoaches`, for each `(Season, TeamID)` take the row with max `LastDayNum` → `CoachName`. This is the coach who led the team into the tournament
- [x] **Build per-coach-season stats** — From `MNCAATourneyCompactResults`, for each `(Season, CoachName)` count wins and games. Join via the coach lookup
- [x] **Implement per-matchup lookup** — For matchup `(S, T1, T2)`, get coach names for S → sum their stats across seasons `< S`. Leakage check: filter is strictly `< S`
- [x] **Compute 2 diff features** — `coach_tourney_win_rate_diff`, `coach_tourney_games_diff` as T1 − T2. Fill 0.0 if coach has no prior history
- [x] **Guard for Women** — Return empty DataFrame if `gender == "W"`

## Phase 3: Wire into training path

- [x] **Add to `build_features()` loop** in [src/feature_builder.py](../../src/feature_builder.py) — gate on `config["features"].get("use_tourney_history", True)` and `config["features"].get("use_coach_history", True)`, following the existing `feature_dfs.append(...)` pattern

## Phase 4: Wire into inference path

- [x] **Add `TourneyHistoryFeatures` to `_build_inference_features()`** — pass `Season=2026`; window `[2021, 2025]` is safe since 2026 results don't exist in the data
- [x] **Add `CoachHistoryFeatures` to `_build_inference_features()`** — use `MTeamCoaches` season 2025 as proxy for coaching staff (same fallback pattern used for seeds/box scores)
- [x] **Ensure column alignment** — inference features must have exactly the same columns as training features; fill any missing with 0.0

## Phase 5: Config & cache

- [x] **Update [configs/baseline.yaml](../../configs/baseline.yaml)** — add under `features:`:
  ```yaml
  use_tourney_history: true
  tourney_history_window: 5
  use_coach_history: true
  ```
- [x] **Delete parquet cache** — remove `outputs/cache/M_train_features.parquet`, `outputs/cache/W_train_features.parquet`, `outputs/cache/M_inference_features.parquet`, `outputs/cache/W_inference_features.parquet`

## Phase 6: Validation

- [x] **Run pipeline** — `python run_pipeline.py --config configs/baseline.yaml` — confirm no errors
- [x] **Confirm new feature columns appear** — check `[feature_builder] Feature columns (N): [...]` in output; 8 new diff cols added (6 tourney + 2 coach); total 23 feature columns
- [x] **Compare CV Brier score** — CV Brier = 0.1738 (new, with tourney + coach history features)
- [x] **Spot-check leakage** — filter in `_window_stats` iterates `range(season - window, season)` which is strictly `< season`; coach stats filtered with `Season < before_season`

---

## Implementation Order
1. Phase 1 — `TourneyHistoryFeatures` class (core logic)
2. Phase 2 — `CoachHistoryFeatures` class
3. Phase 3 — Wire into training path
4. Phase 4 — Wire into inference path
5. Phase 5 — Config update + cache invalidation
6. Phase 6 — Validation run

## Acceptance Criteria
Each task should be:
- **Testable**: CV Brier is measurable; column list is printed by pipeline
- **Atomic**: Each phase can be implemented and tested independently
- **Specific**: Focused on a single class or wiring point
- **Actionable**: Clear source tables and filter conditions are specified above
