# Remaining Improvements Implementation Plan

## Overview

Starting from CV Brier **0.1697** (34 features, `tuned-v2.yaml`, no recency weights, fresh 2026 data). Six phases address the remaining ~0.005 gap to the 0.165 target. Phases are ordered by effort-to-signal ratio: quick feature wins first, structural changes (gender split, ensemble) last. The fold-2 variance (0.176 vs other folds at 0.163–0.169) is the primary diagnostic signal throughout.

## Goals

1. Push CV Brier from 0.1697 toward ≤ 0.165 through incremental, ablation-tested changes
2. Restore the best single Massey predictors (POM/SAG) without dropping the consensus signal
3. Add 2–3 new box-score features with direct EDA grounding (3-pt reliance, margin consistency)
4. Reduce noise from correlated and zero-filled features through audited pruning
5. Optionally separate Men's and Women's models to eliminate structural zero-noise
6. Explore ensemble blending as a final calibration boost

## Non-Goals

1. Do not change the canonical pair ordering (`T1TeamID < T2TeamID`) or leakage guards
2. Do not add features requiring external data not already in `data/`
3. Do not remove the `use_*` config toggle pattern — every new feature must be flag-controlled

## Implementation Steps

### Phase 1: Quick Feature Additions (H3 + H4 + H5)

1. **H3 — Restore individual Massey systems**: In `MasseyFeatures.transform()` in [src/feature_builder.py](src/feature_builder.py), after building the `pivot` table, look up `SystemName == "POM"` and `SystemName == "SAG"` rows and emit `massey_pom_diff` and `massey_sag_diff` alongside the existing `massey_consensus_diff` and `massey_spread_diff`. Add `use_massey_individuals: true` flag to [configs/tuned-v2.yaml](configs/tuned-v2.yaml). Zero-fill for Women's rows, same as consensus. Run H3 alone first as a clean ablation (`--note "ablation-h3-pom-sag"`) before bundling with H4+H5.

2. **H4 — 3-point reliance** (`fg3a_rate_diff`): In `compute_team_stats()` in [src/feature_builder.py](src/feature_builder.py), after the `safe_fga3` line add `agg["fg3a_rate"] = agg["FGA3"] / safe_fga` (FGA3 over total FGA). Add `"fg3a_rate"` to the return columns list and `"fg3a_rate_diff"` to `return_cols` in `BoxScoreFeatures.transform()`. This is already present in `combined` (FGA3 column), requiring one line.

3. **H5 — Margin consistency** (`net_pts_std_diff`): In `compute_team_stats()`, add `NetPts_std=("NetPts", "std")` to the `.agg()` call, then `agg["net_pts_std"] = agg["NetPts_std"] / agg["Games"].replace(0, np.nan)` (per-game std). Expose as `"net_pts_std_diff"`. This is distinct from `net_pts_diff` (mean margin) and captures team fragility.

4. **Run combined ablation**: `--note "h3h4h5-additions"`. Check fold-2 specifically — new Massey signals should reduce the high-variance fold if it contains seasons where consensus rankings diverged from POM.

### Phase 2: Feature Importance Audit + Prune (H2)

5. **Expose importances in `src/model.py`**: After fitting `final_model`, add a sorted `pd.Series` of `final_model.feature_importances_` indexed by `feature_cols` printed to stdout. Also store `"feature_importances": dict(zip(feature_cols, final_model.feature_importances_.tolist()))` in the `run_history.jsonl` entry so importances persist.

6. **Identify and prune**: Focus on these known redundancy clusters:
   - `net_pts_diff` vs `net_eff_diff` (mean margin vs efficiency — pick the higher-gain one)
   - `wins_diff` vs `win_rate_diff` (raw count vs rate from the same season record)
   - `late_net_pts_diff` vs `late_net_eff_diff` (same redundancy in late-season window)
   - `def_reb_diff`, `pf_diff`, `blk_diff`, `stl_diff` (expected low individual signal)
   - Drop bottom 3–5 by gain, re-run with `--note "h2-pruned"`.

7. **Re-tune after pruning**: Run `optuna_tune.py` on the pruned feature set with the expanded search space from Phase 3. A smaller feature set with the same n_trials will explore the space more thoroughly.

### Phase 3: Extended Optuna Re-tuning (H10)

8. **Expand `optuna_tune.py` search space**: Add two missing hyperparameters to the Optuna trial suggest calls:
   - `min_split_gain`: `trial.suggest_float("min_split_gain", 0.0, 0.1)` — directly controls tree regularization
   - `bagging_freq`: `trial.suggest_int("bagging_freq", 1, 10)` — controls subsample frequency
   Increase `n_trials` from 150 to 300.

9. **Save result to `configs/tuned-v3.yaml`** and run pipeline with `--note "h10-optuna-v3"`. Compare fold Briers fold-by-fold against the previous best.

### Phase 4: Gender-Specific Model Routing (H6)

10. **Add `use_gender_split: true` flag** to config. In `src/model.py`, when this flag is on, split `feature_matrix` into Men's (`T1TeamID < 3000`) and Women's (`T1TeamID >= 3000`) subsets, train two separate `LGBMClassifier` instances, compute and report fold Briers per gender, then combine into a single weighted mean. Return a `{"mens": model_m, "womens": model_w}` dict from `train_model()`.

11. **Women's feature set cleanup**: For the Women's sub-model, explicitly exclude zero-filled features from `feature_cols`: `massey_consensus_diff`, `massey_spread_diff`, `massey_pom_diff`, `massey_sag_diff`, `coach_win_rate_diff`, `sos_diff`. Do not just zero-fill — exclude from training entirely so the model doesn't learn useless splits on constants.

12. **Update `src/submitter.py`**: When `use_gender_split` is on, route inference rows to the appropriate model by the same `T1TeamID >= 3000` threshold. Each model uses its own `feature_cols` list.

13. **Tune each sub-model separately**: Women's has ~1,400 training pairs per fold — use smaller `min_child_samples` (≤ 10) and `num_leaves` (≤ 31). Run a separate Optuna study or manual grid for Women's params.

### Phase 5: New Structural Features (H7 + H8)

14. **H7 — Quality win rate**: In [src/feature_builder.py](src/feature_builder.py), in the `WinRateFeatures` class (or a new `ScheduleFeatures` class), implement a 2-pass computation:
    - Pass 1: collect the set of `TeamID`s that have a seed in `m_seeds` / `w_seeds` for the current season
    - Pass 2: filter regular-season game logs to games where the opponent is in that seeded set; compute `quality_win_rate = wins_vs_seeded / games_vs_seeded` per team
    Add `quality_win_rate_diff`. Add `use_quality_win_rate: true` config flag. Guard against teams with zero qualifying games (fillna 0.0).

15. **H8 — Momentum slope**: In `BoxScoreFeatures`, after computing `m_late_stats` and `w_late_stats`, add a momentum calculation: bin games into 2-week DayNum windows (e.g., 73–86, 87–100, 101–114, 115–128), compute `net_eff` per window per team, then fit `np.polyfit(x=[0,1,2,3], y=[eff_w0...eff_w3], deg=1)[0]` to get a slope. Return `momentum_slope_diff`. Guard: require at least 3 games per window or skip (fillna 0.0). Add `use_momentum_slope: true` config flag.

### Phase 6: Ensemble Blend (H9)

16. **Add `use_ensemble: true` flag** and `ensemble_lgbm_weight: 0.75` to config. In `src/model.py`, when enabled, also train a `sklearn.linear_model.LogisticRegression(C=1.0, max_iter=1000)` on the same feature matrix. Expose both models from `train_model()` alongside a `blend_weight` parameter.

17. **In `src/submitter.py`**, when `use_ensemble` is on, blend: `ensemble_lgbm_weight × lgbm_proba + (1 − ensemble_lgbm_weight) × lr_proba`. The LR output is inherently well-calibrated via its sigmoid output, which directly reduces Brier score. Keep clipping to `[0.025, 0.975]` after blending.

18. **Optional XGBoost variant**: If LR blend is positive, try XGBoost as a second component (`xgboost` added to `requirements.txt`). XGBoost level-wise splitting diverges from LightGBM leaf-wise and may capture different patterns.

## Success Criteria

1. CV Brier ≤ 0.167 after Phase 1 (H3+H4+H5 combined)
2. Feature importance audit in `run_history.jsonl` for every run from Phase 2 onward
3. CV Brier ≤ 0.165 after Phase 2–3 (prune + re-tune)
4. Gender-split model shows lower Brier on Women's pairs individually vs combined model
5. Final CV Brier ≤ 0.163 after all phases, targeting submission ≤ 0.165

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| H3 POM/SAG adds noise instead of signal (already captured by consensus) | Low (Brier regresses) | Run H3 alone as isolated ablation before combining with H4+H5 |
| Phase 4 gender split causes Women's model to overfit (only ~1,400 pairs/fold) | Medium | Start with simpler hyperparams for Women's; strong regularization |
| H8 momentum slope is too noisy with sparse late-season windows | Low | Require minimum 3 games/window; fall back to 0.0 |
| Extended Optuna finds local minimum, not global | Low | Run from multiple random seeds; compare against tuned-v2.yaml baseline |
| Feature prune removes a feature that was suppressing another's overfitting | Medium | Always A/B test against previous best before promoting pruned config |
| Fold-2 variance is driven by a specific anomalous season (e.g. 2018 UMBC) | Medium | Print season distribution per fold; if structural, accept the variance |
