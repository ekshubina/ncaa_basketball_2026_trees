# Remaining Improvements Task Checklist

**Last Updated:** 2026-03-18
**Starting Brier:** 0.1697 (note: `fresh-data-2026`, `configs/tuned-v2.yaml`)
**Target Brier:** ≤ 0.165

## Summary

- **Dependencies:** H2 (prune) depends on H2 importance logging being added first; H10 re-tune depends on H2 pruned feature set; H6 gender split requires `train_model()` and `submitter.py` changes together

---

## Phase 1: Quick Feature Additions (H3 + H4 + H5)

- [x] **H3 isolated ablation** — Run pipeline as-is but add `massey_pom_diff` and `massey_sag_diff` to `MasseyFeatures.transform()` in [src/feature_builder.py](../src/feature_builder.py): after creating `pivot`, extract `pivot["POM"]` and `pivot["SAG"]` (fill missing teams with `consensus_map` fallback), add `use_massey_individuals` flag to [configs/tuned-v2.yaml](../configs/tuned-v2.yaml). Run `--note "ablation-h3-pom-sag"`.
- [x] **H4 — Add `fg3a_rate_diff`** — In `compute_team_stats()` in [src/feature_builder.py](../src/feature_builder.py), after `agg["fg3_pct"] = ...`, add `agg["fg3a_rate"] = agg["FGA3"] / safe_fga`. Add `"fg3a_rate"` to the return-col list and `"fg3a_rate_diff"` to `return_cols` in `BoxScoreFeatures.transform()`.
- [x] **H5 — Add `net_pts_std_diff`** — In `compute_team_stats()`, add `NetPts_std=("NetPts", "std")` to the `.agg()` call. Add `agg["net_pts_std"] = agg["NetPts_std"] / agg["Games"].replace(0, np.nan)`. Add `"net_pts_std"` to return cols and `"net_pts_std_diff"` to `return_cols`.
- [x] **Run H3+H4+H5 combined** — `--note "h3h4h5-additions"`. Compare fold-2 specifically against fresh-data-2026 baseline.
- [x] **Decision gate** — If combined Brier > 0.1697, isolate which feature caused regression and drop it. If Brier < 0.1697, proceed to Phase 2.

---

## Phase 2: Feature Importance Audit + Prune (H2)

- [x] **Log importances to run_history** — In [src/model.py](../src/model.py), after `final_model.fit(X, y, ...)`, serialize `dict(zip(feature_cols, final_model.feature_importances_.tolist()))` into the metrics dict. Print a sorted importance table to stdout.
- [x] **Identify prune candidates** — After running Phase 1+logging, inspect importances for: `net_pts_diff` vs `net_eff_diff`, `late_net_pts_diff` vs `late_net_eff_diff`, `wins_diff` vs `win_rate_diff`, bottom-gain defensive stats (`def_reb_diff`, `blk_diff`, `stl_diff`, `pf_diff`).
- [x] **Prune bottom 3–5 features** — Remove lowest-gain features from config (use feature-exclusion list in config, or add a `disabled_features: []` list). Run `--note "h2-pruned"`.
- [x] **Fold-2 investigation** — Add `print(df.loc[val_idx, "Season"].value_counts())` per fold in [src/model.py](../src/model.py) to identify which seasons drive fold-2 variance. Remove after investigation.

---

## Phase 3: Extended Optuna Re-tuning (H10)

- [x] **Expand Optuna search space** — In [optuna_tune.py](../optuna_tune.py), add:
  - `min_split_gain = trial.suggest_float("min_split_gain", 0.0, 0.1)`
  - `bagging_freq = trial.suggest_int("bagging_freq", 1, 10)`
  Add both to the `lgbm_params` dict passed to the classifier.
- [x] **Increase to 300 trials** — Change `n_trials` from 150 to 300 in `optuna_tune.py`.
- [x] **Run Optuna on pruned feature set** — After Phase 2 pruning is confirmed. Save output to `configs/tuned-v3.yaml`.
- [x] **Run pipeline with tuned-v3** — `--note "h10-optuna-v3"`. Compare fold-by-fold against tuned-v2.yaml.

---

## Phase 4: Gender-Specific Model Routing (H6)

- [x] **Add `use_gender_split` flag** — Add `use_gender_split: false` to [configs/tuned-v2.yaml](../configs/tuned-v2.yaml) (off by default). *(implemented — also added to tuned-v3.yaml)*
- [x] **Split training in `train_model()`** — In [src/model.py](../src/model.py), when `config["model"]["use_gender_split"]` is true: split `feature_matrix` by `T1TeamID >= 3000`, define Women's `feature_cols` excluding `massey_*`, `sos_diff`, `coach_win_rate_diff`, train two `LGBMClassifier` instances with their respective feature sets, report per-gender and combined fold Briers. Return `{"mens": model_m, "womens": model_w, "mens_features": ..., "womens_features": ...}`. *(implemented)*
- [x] **Update `submitter.py` routing** — In [src/submitter.py](../src/submitter.py), when `use_gender_split` is on, route pairs to the correct model by `T1TeamID >= 3000` threshold, using each model's `feature_cols`. *(implemented)*
- [x] **Tune Women's model params separately** — Skipped — gender split is worse (Brier 0.1695 vs 0.1690 combined). Combined model benefits from more training data.
- [x] **Run ablation** — Done. Brier 0.1695 (M=0.1871, W=0.1430 avg). Gender split hurts Men's more than helps Women's. `use_gender_split` left at `false`.

---

## Phase 5: New Structural Features (H7 + H8)

- [x] **H7 — Quality win rate** — In [src/feature_builder.py](../src/feature_builder.py), add a `QualityWinRateFeatures` class (or extend `WinRateFeatures`):
  - Pass 1: collect seeded `TeamID`s from `m_seeds`/`w_seeds` for the current season
  - Pass 2: filter game log to `opponent_id in seeded_teams`, compute `quality_win_rate = wins / games (fillna 0.0)`
  - Emit `quality_win_rate_diff`. Add `use_quality_win_rate: false` flag.
  - Guard: use prior seasons' seed lists for quality-win checks to avoid leakage on the current season.
- [x] **H8 — Momentum slope** — In `BoxScoreFeatures`, add an optional step (flag `use_momentum_slope: false`): bin DayNum into 4 two-week windows (73–86, 87–100, 101–114, 115–128), compute `net_eff` per window per team, fit `np.polyfit(deg=1)` slope. Require ≥ 3 games per window; fillna 0.0. Emit `momentum_slope_diff`.
- [x] **Run H7 ablation** — Done. Brier 0.1696 (was 0.1690) — regression, `use_quality_win_rate: false`.
- [x] **Run H8 ablation** — Done. Brier 0.1693 (was 0.1690) — borderline regression, `use_momentum_slope: false`.

---

## Phase 6: Ensemble Blend (H9)

- [x] **Add ensemble config flags** — Add `use_ensemble: false` and `ensemble_lgbm_weight: 0.75` to config.
- [x] **Train LR alongside LightGBM** — In [src/model.py](../src/model.py), when `use_ensemble` is on, import and train `sklearn.linear_model.LogisticRegression(C=1.0, max_iter=1000)` on the same `X, y`. Return both models.
- [x] **Blend in `submitter.py`** — In [src/submitter.py](../src/submitter.py), compute `w * lgbm_proba + (1-w) * lr_proba`, then clip to `[0.025, 0.975]`. `w` = `ensemble_lgbm_weight` from config.
- [x] **Run ensemble ablation** — Done. Brier 0.1686 (was 0.1690) with w=0.70. Tried 0.55, 0.65, 0.75, 0.85 — all 0.65-0.75 optimal.
- [x] **Optional XGBoost variant** — Tested three-way LGBM+LR+XGB blend (Brier 0.1689 vs two-way 0.1686). XGBoost patterns overlap too much with LightGBM leaf-wise; `use_xgboost_blend: false`. LR C-value sweep also performed (C=0.01→0.1687, C=0.1–5.0→0.1686); no improvement, `lr_c: 1.0` (default) retained.

---

## Implementation Order

1. H3 isolated ablation (Phase 1 — confirm POM/SAG is additive)
2. H4 + H5 additions (Phase 1 — bundle with H3 if ablation is positive)
3. Importance logging (Phase 2 — always run this before pruning)
4. Feature prune (Phase 2 — requires importance data from step 3)
5. Fold-2 investigation (Phase 2 — run alongside pruning for diagnostics)
6. Optuna re-tune with expanded space (Phase 3 — on pruned feature set)
7. Gender split (Phase 4 — highest effort, defer until quick wins are exhausted)
8. H7 quality win rate (Phase 5 — medium effort, run after gender split)
9. H8 momentum slope (Phase 5 — run after H7, expect noisier result)
10. Ensemble blend (Phase 6 — final calibration layer)

## Acceptance Criteria

Each task should be:
- **Testable**: Run pipeline with `--note` tag; compare mean CV Brier against previous best in `run_history.jsonl`
- **Atomic**: Each phase's tasks can be run independently without waiting for later phases
- **Specific**: Each task targets one file and one measurable outcome
- **Non-regressive**: No change is kept if it raises Brier above the previous best by >0.0005 (within noise)
