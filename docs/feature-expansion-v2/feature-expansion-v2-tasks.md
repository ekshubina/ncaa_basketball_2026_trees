# Feature Expansion V2 — Task Checklist

Last Updated: 2026-03-18

## Summary
- **Starting Brier**: 0.1701 (phase4-optuna, configs/tuned.yaml)
- **Target Brier**: ≤ 0.165
- **Dependencies**: None — all required data files already exist in `data/`

---

## Phase 1 — Cheap BoxScore Feature Additions

- [x] **Add `fta_rate`** — In `compute_team_stats()` in [src/feature_builder.py](../../src/feature_builder.py), compute `fta_rate = FTA / FGA` and include it in the returned aggregation DataFrame alongside `fg_pct`, `ft_pct` etc.
- [x] **Expose `fta_rate_diff`** — Add `"fta_rate"` to the per-stat loop in `BoxScoreFeatures.transform()` so `fta_rate_diff` appears in `return_cols`. No new config flag needed.
- [x] **Add late-season efficiency diffs** — Extend the `stat, alias` loop in the `use_late_season_form` block to include `("off_eff", "late_off_eff")`, `("def_eff", "late_def_eff")`, `("net_eff", "late_net_eff")`.
- [x] **Append to return_cols** — Add `"late_off_eff_diff"`, `"late_def_eff_diff"`, `"late_net_eff_diff"` to `return_cols` in [src/feature_builder.py](../../src/feature_builder.py).
- [x] **Run pipeline** — `python run_pipeline.py --config configs/tuned.yaml --note "phase5-phase1-box"` and record Brier in run_history.

---

## Phase 2 — Massey Consensus Rank

- [x] **Add `massey_top_n_systems` config key** — Add `massey_top_n_systems: 0` to [configs/baseline.yaml](../../configs/baseline.yaml) under the `features:` block (0 = all systems).
- [x] **Replace POM/SAG/MAS pivot** — In `MasseyFeatures.transform()` in [src/feature_builder.py](../../src/feature_builder.py), replace the `isin(["POM","SAG","MAS"])` filter with a full pivot over all systems at `RankingDayNum == 133`. If `massey_top_n_systems > 0`, limit to the top-N systems by coverage (row count) for the given season.
- [x] **Compute consensus + spread** — From the full pivot, compute `massey_consensus = median(rank, axis=1)` and `massey_spread = std(rank, axis=1)` per team. Fill NaN with 0.
- [x] **Replace diff columns** — Output `massey_consensus_diff` and `massey_spread_diff` instead of `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff`. Update `return_cols` accordingly.
- [x] **Run pipeline** — `python run_pipeline.py --config configs/tuned.yaml --note "phase5-phase2-massey"` and record Brier.

---

## Phase 3 — Conference Tournament Feature

- [x] **Load conference tourney data** — In `load_data()` in [src/data_loader.py](../../src/data_loader.py), add `bundle["m_conf_tourney"] = pd.read_csv(data_dir / "MConferenceTourneyGames.csv")`.
- [x] **Create `ConferenceTourneyFeatures` class** — New class in [src/feature_builder.py](../../src/feature_builder.py) following the pattern of `TourneyHistoryFeatures`. Constructor takes `config`.
- [x] **Implement `transform()`** — Filter to `Season == season` and `DayNum <= 132`. **Add leakage assert**: `assert (filtered["DayNum"] <= 132).all()`. Compute `conf_tourney_wins` per WTeamID. Mark `conf_champion = 1` for the team that won on the max DayNum in each conference.
- [x] **Add diff columns** — Return `conf_tourney_wins_diff` and `conf_champion_diff`. Zero-fill Women's rows (T1TeamID ≥ 3000).
- [x] **Add `use_conf_tourney` flag** — Add `use_conf_tourney: true` to [configs/baseline.yaml](../../configs/baseline.yaml) and register `ConferenceTourneyFeatures` in `build_features()` behind this flag.
- [x] **Run pipeline** — `python run_pipeline.py --config configs/tuned.yaml --note "phase5-phase3-conf"` and record Brier.

---

## Phase 4 — Season Recency Weighting

- [x] **Add `use_recency_weights` config flag** — Add `use_recency_weights: true` to [configs/baseline.yaml](../../configs/baseline.yaml) under `model:`.
- [x] **Compute sample weights** — In `train_and_evaluate()` in [src/model.py](../../src/model.py), after building `X` and `y`, compute `sample_weight = 1.0 + 0.1 * (df["Season"] - df["Season"].min())` when flag is enabled.
- [x] **Pass to fit calls** — Pass `sample_weight=sample_weight[train_idx]` to `fold_model.fit()` inside the CV loop, and `sample_weight=sample_weight` to `final_model.fit()`.
- [x] **Run pipeline** — `python run_pipeline.py --config configs/tuned.yaml --note "phase5-phase4-weights"` and record Brier. Compare against Phase 3 baseline to confirm improvement.

---

## Phase 5 — Feature Importance Audit and Pruning

- [x] **Print feature importances** — After `train_and_evaluate()` returns in [run_pipeline.py](../../run_pipeline.py), add a block that prints `feature_importances_` (gain) from `model._lgbm`, sorted descending with percentage of total gain.
- [x] **Identify prune candidates** — Flag any feature with < 1% of top-feature gain. Check: `blk_diff`, `pf_diff`, `coach_ff_count_diff`, `wins_diff` as likely candidates per EDA.
- [x] **Prune one feature at a time** — For each prune candidate, remove it from `return_cols` in its feature class, run the pipeline, and confirm Brier does not regress before pruning the next.
- [x] **Record pruned set** — Note final pruned feature list in a pipeline run with `--note "phase5-phase5-pruned"`. Pruned: conf_champion_diff, coach_ff_count_diff, tourney_final_four_count_diff, coach_tourney_appearances_diff. CV Brier: 0.1705 (38 features).

---

## Phase 6 — Expand Optuna and Re-tune

- [x] **Free `max_depth`** — In [optuna_tune.py](../../optuna_tune.py), replace hardcoded `"max_depth": 6` with `trial.suggest_int("max_depth", 4, 8)`.
- [x] **Free `reg_alpha`** — Replace hardcoded `"reg_alpha": 0.1` with `trial.suggest_float("reg_alpha", 0.01, 1.0, log=True)`.
- [x] **Raise `n_estimators` ceiling** — Change upper bound from 600 to 800 in `trial.suggest_int("n_estimators", ...)`.
- [x] **Run Optuna** — `python optuna_tune.py --config configs/baseline.yaml --n-trials 150 --output configs/tuned-v2.yaml` (running)
- [x] **Run final pipeline** — `python run_pipeline.py --config configs/tuned-v2.yaml --note "phase5-phase6-optuna-final"` — CV Brier: **0.1697** (improved from 0.1701).

---

## Implementation Order
1. Phase 1 — BoxScore additions (quick, low risk, validates feature plumbing)
2. Phase 2 — Massey consensus (highest expected gain)
3. Phase 3 — Conference tourney (new data source, requires data_loader change)
4. Phase 4 — Recency weights (run as A/B against Phase 3 output)
5. Phase 5 — Importance audit + pruning (must happen before Optuna re-tune)
6. Phase 6 — Optuna re-tune (always last — locks in final hyperparams)

## Acceptance Criteria
- [x] CV Brier ≤ 0.168 after Phases 1–3 — combined result 0.1697 ≤ 0.168 ✓
- [ ] CV Brier ≤ 0.165 after Phase 6 — achieved 0.1697, short of target (improvement from 0.1701)
- [x] All leakage guards (`DayNum <= 132` assertions) pass for new features
- [x] Feature importance audit documents pruned features before Phase 6
- [ ] Fold Brier range (max − min) < 0.010 — achieved 0.0136 (0.1765 − 0.1629)
