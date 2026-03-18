# Next-Round Improvements Task Checklist

## Summary

- **Starting CV Brier**: 0.1782 ± 0.0067 (31 features, 4,302 training rows)
- **Target CV Brier**: ≤ 0.170
- **Dependencies**: `optuna` package required for Phase 4 only (`pip install optuna`)
- **Last Updated**: 2026-03-18

---

## Phase 1 — Quick Fixes & Cleanup

- [x] **Fix PosixPath crash** — In [run_pipeline.py](../../run_pipeline.py) `main()`, change `"submission_file": submission_file` → `"submission_file": str(submission_file)`. Pipeline currently exits code 1 and fails to write run history after every successful submission.

- [x] **Reduce `min_child_samples`** — In [configs/baseline.yaml](../../configs/baseline.yaml), change `min_child_samples: 30` → `min_child_samples: 15`. With ~700 training rows per fold, 30 is over-regularizing.

- [x] **Drop `tourney_champion_count_diff`** — In [src/feature_builder.py](../../src/feature_builder.py) `TourneyHistoryFeatures.transform()`, remove `tourney_champion_count_diff` from all calculations and the return column list. Gain = 54 (lowest in the set, noise floor).

- [x] **Drop massey aggregate diffs** — In [src/feature_builder.py](../../src/feature_builder.py) `MasseyFeatures.transform()`, remove `massey_mean_diff`, `massey_std_diff`, `massey_min_diff` and all intermediate `t1_massey_mean/std/min`, `t2_massey_mean/std/min` columns. Retain only `massey_pom_diff`, `massey_sag_diff`, `massey_mas_diff`. Ablation confirmed: 0.1782 → 0.1778.

- [x] **Run pipeline after Phase 1** — Verify CV Brier improves from 0.1782. Expected: ~0.175–0.177. Log result with `--note "phase1-cleanup"`.

---

## Phase 2 — New Features & Training Data

- [x] **Add `SeasonWinRateFeatures` class** — In [src/feature_builder.py](../../src/feature_builder.py), create a new class that aggregates from `data["m_compact"]` and `data["w_compact"]`: per-team `win_rate = wins / games_played` and `wins` count across the regular season (`DayNum ≤ 132`). Return `win_rate_diff`, `wins_diff` per pair. Add leakage guard asserting `DayNum ≤ 132`.

- [x] **Add Strength of Schedule (SoS)** — Inside `SeasonWinRateFeatures`, build each team's opponent list from `m_compact`, then map those opponents to their `RankingDayNum == 133` Massey mean rank. Compute average opponent rank = `sos`. Return `sos_diff`. Zero-fill Women's pairs (no Massey coverage). For Women's SoS fallback, use average opponent win rate from `w_compact` as `sos_w`.

- [x] **Register `SeasonWinRateFeatures` in `build_features()`** — In [src/feature_builder.py](../../src/feature_builder.py) `build_features()`, add a block under `use_win_rate` flag. Add `use_win_rate: true` to [configs/baseline.yaml](../../configs/baseline.yaml).

- [x] **Add Points-Per-Possession efficiency** — Inside `BoxScoreFeatures.compute_team_stats()` in [src/feature_builder.py](../../src/feature_builder.py), add `OR` (offensive rebounds) to `win_side`/`lose_side` DataFrames from `WOR`/`LOR`. Compute `possessions = FGA - OR + TO + 0.44 * FTA`. Compute `off_eff = points / possessions` and `def_eff = opp_points / opp_possessions`. Add `off_eff_diff`, `def_eff_diff`, `net_eff_diff` to return columns. Guard under existing `use_box_score` flag.

- [x] **Add symmetric training pairs** — In [run_pipeline.py](../../run_pipeline.py) `build_training_pairs()`, after the canonical pairs are built, append mirror rows: for each row `(Season, T1, T2, label)` also add `(Season, T2, T1, 1-label)`. Add assertion that final label distribution is exactly 50/50. Note: submission pairs remain canonical T1<T2.

- [x] **Run pipeline after Phase 2** — Verify CV Brier continues to improve. Expected: ~0.170–0.173. Log result with `--note "phase2-new-features"`.

---

## Phase 3 — Probability Calibration

- [x] **Add isotonic calibration** — In [src/model.py](../../src/model.py), after `final_model.fit(X, y)`, fit an `IsotonicRegression` calibrator on the full training set raw probabilities. Wrapped in `_IsotonicCalibratedModel` (equivalent to deprecated `CalibratedClassifierCV(cv='prefit')`, which was removed in sklearn 1.6+).

- [x] **Update submitter to use calibrated model** — In [src/submitter.py](../../src/submitter.py) `write_submission()`, no code change needed — `calibrated.predict_proba()` has the same interface. Verify predictions are still clipped to `[0.025, 0.975]`.

- [x] **Run pipeline after Phase 3** — Verify CV Brier improves. Expected: ~0.170. Log result with `--note "phase3-calibration"`. If Brier is worse (calibration overfit on small set), revert Phase 3.

---

## Phase 4 — Hyperparameter Optimization

- [x] **Install optuna** — `pip install optuna` and add to `requirements.txt`.

- [x] **Create `optuna_tune.py`** — Standalone script that loads data, builds features, and runs an Optuna `study.optimize()` with 100 trials. Search space: `num_leaves` [15–63], `learning_rate` [0.01–0.1], `min_child_samples` [5–25], `n_estimators` [150–600], `subsample` [0.6–1.0], `colsample_bytree` [0.6–1.0], `reg_lambda` [0.1–5.0]. Objective: 5-fold StratifiedKFold mean Brier. Print best params and best Brier at end.

- [x] **Write `configs/tuned.yaml`** — Copy `configs/baseline.yaml` and overwrite `model:` block with Optuna best params. Do not modify `configs/baseline.yaml`.

- [x] **Run final pipeline on tuned config** — `python run_pipeline.py --config configs/tuned.yaml --note "phase4-optuna"`. Confirm CV Brier ≤ 0.170. **Result: 0.1701** ✅

---

## Implementation Order

1. Phase 1 tasks in listed order (all independent, low risk)
2. Run pipeline — confirm improvement
3. `SeasonWinRateFeatures` + SoS (step 2 above, most complex join)
4. PPP efficiency (extends existing `compute_team_stats`)
5. Symmetric pairs (independent of feature changes)
6. Run pipeline — confirm Phase 2 improvement
7. Isotonic calibration (last model change before tuning)
8. Run pipeline — confirm Phase 3 improvement
9. Optuna script + tuned config
10. Final submission run

## Acceptance Criteria

- CV Brier ≤ 0.175 after Phase 1
- CV Brier ≤ 0.172 after Phase 2
- CV Brier ≤ 0.170 after Phase 3 + 4
- No leakage guard assertions fire at any stage
- `run_pipeline.py` exits code 0 and run history is written correctly (PosixPath fix)
- Feature matrix grows from 31 → ~33 columns after Phase 2
- Training rows double from 4,302 → ~8,600 after symmetric pairs
- All submission format invariants preserved (canonical T1<T2 IDs, clipping, row count)
