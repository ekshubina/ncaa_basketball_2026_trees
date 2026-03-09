# Baseline Improvements Task Checklist

## Summary

- **Baseline**: CV Brier 0.1812, 17 features, 4,302 training rows
- **Target**: CV Brier ≤ 0.175 after all phases
- **Dependencies**: None — all data already loaded in `DataBundle`; no new packages
- **Last Updated**: 2026-03-09

---

## Phase 1 — Expand Existing Feature Groups

- [x] **H1a: Extend `compute_team_stats()`** — In [src/feature_builder.py](../../src/feature_builder.py), add columns `FGM3`, `FGA3`, `FTM`, `FTA`, `DR`, `Blk`, `Stl`, `PF` to the `win_side` and `lose_side` DataFrames inside `compute_team_stats()`. Map `WDR`/`LDR`, `WBlk`/`LBlk`, `WStl`/`LStl`, `WPF`/`LPF`, `WFGM3`/`LFGM3`, `WFGA3`/`LFGA3`, `WFTM`/`LFTM`, `WFTA`/`LFTA` from the detailed results DataFrame.

- [x] **H1b: Aggregate new box-score stats** — In the `agg` groupby inside `compute_team_stats()`, add sum aggregations for `FGM3`, `FGA3`, `FTM`, `FTA`, `DR`, `Blk`, `Stl`, `PF`. Compute derived rates: `fg3_pct = FGM3/FGA3`, `ft_pct = FTM/FTA`, `def_reb = DR/Games`, `blk = Blk/Games`, `stl = Stl/Games`, `pf = PF/Games`. Use `replace(0, np.nan)` for zero-denominator safety.

- [x] **H1c: Add 6 new diff columns** — In `BoxScoreFeatures.transform()`, extend the `stat` loop to include `fg3_pct`, `ft_pct`, `def_reb`, `blk`, `stl`, `pf`. Add them to the return column list: `fg3_pct_diff`, `ft_pct_diff`, `def_reb_diff`, `blk_diff`, `stl_diff`, `pf_diff`.

- [x] **H2a: Pivot POM/SAG/MAS at DayNum 133** — In `MasseyFeatures.transform()`, after the existing aggregate calc, filter `massey_s` to `SystemName.isin(['POM', 'SAG', 'MAS'])` and pivot to wide format: one column per system (`pom_rank`, `sag_rank`, `mas_rank`) per `TeamID`.

- [x] **H2b: Add 3 system diff columns** — Map `pom_rank`, `sag_rank`, `mas_rank` onto `T1TeamID` and `T2TeamID`; zero-fill missing (same pattern as existing `massey_mean`). Zero-fill Women's rows. Add `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff` to return columns.

- [x] **Run pipeline after Phase 1** — Verify CV Brier improves from 0.1812. Expected: ~0.174–0.178. If Brier rises, investigate correlation between new features and `net_pts_diff` for redundancy.

---

## Phase 2 — New Feature Groups

- [x] **H3a: Build coach career stats** — In `CoachHistoryFeatures.transform()`, aggregate from `data["m_tourney_compact"]` and `data["m_coaches"]`: for each `CoachName`, compute `career_appearances` (distinct seasons with ≥1 tourney game), `career_wins`, `career_win_rate`, `career_ff_count` (seasons with ≥5 wins). Apply strict `Season < current_season` filter (no leakage).

- [x] **H3b: Join coach to team** — For the current season, identify each team's head coach using `data["m_coaches"]` where `Season == current_season AND FirstDayNum <= 133 <= LastDayNum`. Map the career stats onto `T1TeamID` and `T2TeamID`. Zero-fill teams with no head coach match.

- [x] **H3c: Add 3 coach diff columns** — Compute `coach_tourney_appearances_diff`, `coach_win_rate_diff`, `coach_ff_count_diff`. Register `CoachHistoryFeatures` in `build_features()` under `feature_flags.get("use_coach_history", True)`.

- [x] **H4a: Compute late-season box-score stats** — In `BoxScoreFeatures.transform()`, add a second call to `compute_team_stats()` filtered to `DayNum >= 103` (and still `≤ 132`). Name the result `m_late_stats` / `w_late_stats`.

- [x] **H4b: Add late-season form config flag** — Add `use_late_season_form: true` to [configs/baseline.yaml](../../configs/baseline.yaml) under the `features:` block.

- [x] **H4c: Add 2 late-season diff columns** — Map `late_fg_pct` and `late_net_pts` from `m_late_stats`/`w_late_stats` onto pairs (same Men's/Women's split logic as existing stats). Add `late_fg_pct_diff` and `late_net_pts_diff` to the return columns. Guard this block behind `feature_flags.get("use_late_season_form", True)`.

- [x] **Run pipeline after Phase 2** — Verify CV Brier continues to improve. If Brier is worse than after Phase 1, increase `min_child_samples` to 30 and decrease `n_estimators` to 300 in config before re-running.

---

## Phase 3 — Model Quality

- [x] **H7: Fix feature name warning** — In [src/model.py](../../src/model.py), replace `X_train = X[train_idx]` / `X_val = X[val_idx]` with DataFrame slices: `X_train = pd.DataFrame(X[train_idx], columns=feature_cols)` and `X_val = pd.DataFrame(X[val_idx], columns=feature_cols)`. Do the same for `X_inf` in [src/submitter.py](../../src/submitter.py) `write_submission()`. Verify no `UserWarning` in pipeline output.

- [x] **H6: Tune `tourney_history_window`** — Run pipeline three times with `tourney_history_window: 3`, `5`, `10` in [configs/baseline.yaml](../../configs/baseline.yaml). Record CV Brier for each. Update config to the best value.

---

## Implementation Order

1. H1a → H1b → H1c (box score expansion — single method, low risk)
2. H2a → H2b (Massey system pivot — independent of H1)
3. Run pipeline to validate Phase 1 gain
4. H3a → H3b → H3c (coach history — requires careful join logic)
5. H4a → H4b → H4c (late-season form — reuses `compute_team_stats`)
6. Run pipeline to validate Phase 2 gain; tune regularisation if needed
7. H7 (feature name fix — cosmetic, safe anytime)
8. H6 (window tuning — last, requires stable feature set)

## Acceptance Criteria

- CV Brier ≤ 0.178 after Phase 1
- CV Brier ≤ 0.175 after Phase 2
- No leakage guard assertions fire at any stage
- No `UserWarning` about feature names after H7
- `use_coach_history: true` in config actually applies coach features (currently silently ignored)
- All existing submission format invariants preserved (IDs, clipping, row count)
