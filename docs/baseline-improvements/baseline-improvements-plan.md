# Baseline Model Improvements Implementation Plan

## Overview

The current pipeline achieves a CV Brier score of **0.1812**, beating the seed-only baseline (0.1930) by 6.1% relative. This plan adds five targeted feature enhancements across three phases to push the score toward **~0.172–0.175**. All changes are additive — no existing features are removed or altered. The training set is 4,302 rows (Men's + Women's tournament games, 2003–2025) with 17 current features.

## Goals

1. Add 6 new box-score features exploiting the strongest EDA-identified separators (blocks, defensive rebounds, free-throw rate, 3-point efficiency)
2. Add POM/SAG/MAS as standalone Massey features — the three highest-accuracy individual ranking systems
3. Implement the missing `CoachHistoryFeatures` class (config flag already exists but is never consumed)
4. Add a late-season form split (final 30 days of regular season) to capture momentum
5. Fix the feature-name warning in model training to unlock native LightGBM feature importance

## Non-Goals

- H5 (Massey rank trend Day 100→133): deferred — requires a second Massey filter pass, some systems lack Day-100 coverage; revisit after evaluating Phase 1+2 gains
- Changing the submission format, CV strategy, or pair-building logic
- Adding external data sources not already in `data/`

## Implementation Steps

### Phase 1 — Expand Existing Feature Groups

1. In `BoxScoreFeatures.transform()` ([src/feature_builder.py](../../src/feature_builder.py)), extend `compute_team_stats()` to also aggregate `FGM3`, `FGA3`, `FTM`, `FTA`, `DR`, `Blk`, `Stl`, `PF`. Add 6 new diff columns: `fg3_pct_diff`, `ft_pct_diff`, `def_reb_diff`, `blk_diff`, `stl_diff`, `pf_diff`.

2. In `MasseyFeatures.transform()` ([src/feature_builder.py](../../src/feature_builder.py)), after the existing aggregate calc, pivot the three target systems (`POM`, `SAG`, `MAS`) to wide format at `RankingDayNum == 133`. Add 3 diff columns: `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff`. Zero-fill Women's rows as per existing convention. Systems are confirmed present in the data.

### Phase 2 — New Feature Groups

3. Implement `CoachHistoryFeatures` class in [src/feature_builder.py](../../src/feature_builder.py). Using `data["m_coaches"]`, determine each team's head coach at tournament time (first coach with `FirstDayNum <= 133 <= LastDayNum`), then aggregate that coach's career tournament appearances, win rate, and Final Four count across all programs. Add 3 diff features: `coach_tourney_appearances_diff`, `coach_win_rate_diff`, `coach_ff_count_diff`. Register under the existing `use_coach_history` flag in `build_features()`.

4. In `BoxScoreFeatures.transform()` ([src/feature_builder.py](../../src/feature_builder.py)), add a late-season form calculation restricted to `DayNum >= 103` (final ~30 days of regular season). Add 2 diff columns: `late_fg_pct_diff`, `late_net_pts_diff`. Control with a new `use_late_season_form` flag in [configs/baseline.yaml](../../configs/baseline.yaml). DayNum ≤ 132 leakage guard is still satisfied. Works for both Men's and Women's.

### Phase 3 — Model Quality

5. In [src/model.py](../../src/model.py), pass `pd.DataFrame(X_train, columns=feature_cols)` and `pd.DataFrame(X_val, columns=feature_cols)` to `fit()` and `predict_proba()` instead of raw `.values` arrays. This resolves the per-fold `UserWarning` and enables native LightGBM feature importance analysis.

6. In [configs/baseline.yaml](../../configs/baseline.yaml), benchmark `tourney_history_window` values of `3`, `5` (current default), and `10`. No code changes required.

## Success Criteria

1. CV Brier improves from 0.1812 to ≤ 0.178 after Phase 1 alone
2. No leakage guard assertions fail
3. No `UserWarning` about feature names emitted during training (Phase 3)
4. `use_coach_history: true` actually applies `CoachHistoryFeatures` (currently silently ignored)
5. Feature matrix column count increases from 17 to ~26 after all phases

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Overfitting from ~9 new features on 4,302 rows | Medium | If CV Brier rises, increase `min_child_samples` to 30 and reduce `n_estimators` to 300 in config |
| Coach join complexity (mid-season changes) | Low | Use `FirstDayNum <= 133 <= LastDayNum` filter; take first match if multiple coaches listed |
| Late-season sample sparsity for low-major teams | Low | Zero-fill teams with < 3 late-season games; threshold configurable |
| POM/SAG/MAS coverage gaps in early seasons | Low | Zero-fill missing values; same pattern as existing Massey aggregate code |
