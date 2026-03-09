# Tourney History Features Implementation Plan

## Overview
The baseline model uses only single-season features (seeds, Massey rankings, box scores). This plan adds two new feature classes that capture cross-season tournament pedigree: past tournament performance per team, and a coach's career tournament track record. Both feature groups are computed with a strict `Season < S` filter per training row to guarantee zero data leakage.

## Goals
1. Add `TourneyHistoryFeatures` — per-team rolling tournament win/appearance/round history over a configurable window (default: last 5 seasons)
2. Add `CoachHistoryFeatures` (Men's only) — career tournament win rate for the coach active in season S
3. Wire both into training and inference paths without touching the model or submission writer
4. Invalidate the parquet cache so features are rebuilt on next run

## Non-Goals
- Changing the model type or hyperparameters
- Adding Women's coach history (no `WTeamCoaches` data available)
- Modifying the data loader or submission writer

---

## Implementation Steps

### Phase 1: `TourneyHistoryFeatures` class

Add to [src/feature_builder.py](../../src/feature_builder.py) after `BoxScoreFeatures`.

**Logic:**
1. Load `{prefix}NCAATourneyCompactResults` — each row is one game with `WTeamID`, `LTeamID`, `Season`.
2. For each team-season, count their wins (appearances as `WTeamID`) and games played (appearances as either team). Games played = total appearances, including the loss (a team that lost R1 played exactly 1 game).
3. Derive deepest round from wins in that season: 0 wins = R1 exit, 1 = R2, 2 = Sweet 16, 3 = Elite 8, 4 = Final Four, 5 = Runner-up, 6 = Champion. This works because a team must win every prior game to reach each round.
4. For each matchup `(Season=S, T1, T2)`, filter the above lookup to `prior_season ∈ [S-window, S-1]` and aggregate:
   - `tourney_appearances_{W}yr`: count of seasons with at least one game
   - `tourney_wins_{W}yr`: total wins across window
   - `tourney_win_rate_{W}yr`: wins / games played (0.0 if no history)
   - `best_round_{W}yr`: max round reached across window (0 if no appearances)
   - `final_four_count_{W}yr`: seasons where round ≥ 4 (Final Four or better)
   - `champion_count_{W}yr`: seasons where wins == 6
5. All features output as T1 − T2 diffs.

**Leakage guarantee:** The filter `prior_season < S` is applied per matchup row, not globally. A 2024 training row only sees 2023 and earlier history.

---

### Phase 2: `CoachHistoryFeatures` class

Add to [src/feature_builder.py](../../src/feature_builder.py) after `TourneyHistoryFeatures`. Men's only.

**Logic:**
1. Load `MTeamCoaches` — columns: `Season, TeamID, FirstDayNum, LastDayNum, CoachName`. A team can have multiple coach rows per season (mid-season change); take the coach with the highest `LastDayNum` (active at tournament time).
2. Build a `(Season, TeamID) → CoachName` lookup for the tournament-time coach.
3. Build a `(Season, CoachName) → {wins, games}` lookup from `MNCAATourneyCompactResults`.
4. For each matchup `(Season=S, T1, T2)`:
   - Look up coach for T1 and T2 in season S.
   - Sum that coach's wins and games across all seasons `< S` (all teams they ever coached).
   - Output: `coach_tourney_win_rate_diff`, `coach_tourney_games_diff`.
5. Fall back to 0.0 for teams with no coach record or no prior coach tournament history.

**Leakage guarantee:** Coach stats are filtered to `prior_season < S` per matchup row — a coach's 2024 tournament run is invisible when building 2024 training features.

---

### Phase 3: Wire into `build_features()` and `_build_inference_features()`

In [src/feature_builder.py](../../src/feature_builder.py):

**Training path** (inside `build_features()` loop):
- Add blocks gated on `config["features"].get("use_tourney_history", True)` and `config["features"].get("use_coach_history", True)`
- Join results onto the existing `feature_dfs` list using the same `set_index(["Season", "T1_id", "T2_id"])` + `join(..., how="left")` pattern

**Inference path** (inside `_build_inference_features()`):
- For `TourneyHistoryFeatures`: pass `inference_season=2026`, so window is `[2021, 2025]` — no guard needed since 2026 results don't exist yet
- For `CoachHistoryFeatures`: look up coach for season 2025 (most recent available in `MTeamCoaches`) as proxy for 2026 coaching staff

---

### Phase 4: Update config

Add to [configs/baseline.yaml](../../configs/baseline.yaml):

```yaml
features:
  use_tourney_history: true
  tourney_history_window: 5
  use_coach_history: true
```

---

### Phase 5: Invalidate cache

Delete `outputs/cache/M_train_features.parquet`, `outputs/cache/W_train_features.parquet`, and their inference counterparts before running so the new features are built from scratch.

---

## Success Criteria
1. Pipeline runs end-to-end without errors
2. Feature column count increases by ~14 new diff columns (6 tourney history × 2 per team collapsed to diff + 2 coach)
3. CV Brier score (mean across 5 folds) is lower than the baseline value
4. No season S training row contains any feature value derived from season S or later data (verifiable by inspection of the per-matchup filter logic)

## Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Many early seasons have no history (window spans pre-data years) | Medium | Fill missing with 0.0 — teams with no history treated as neutral |
| Coach name spelling inconsistencies across seasons | Low | Coach lookup is exact string match on `CoachName` from the same CSV — Kaggle normalizes it |
| Mid-season coach changes affect tournament coach lookup | Low | Always take the coach with highest `LastDayNum` per season |
| New features add noise for Women (no coach, sparse history) | Low | Features fillna(0) and logistic regression will down-weight noisy inputs |
| Cached parquet files from old run are used | High | Explicitly delete cache before running, or set `cache: false` temporarily |
