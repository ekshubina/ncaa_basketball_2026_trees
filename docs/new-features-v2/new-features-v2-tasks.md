# New Features V2 — Task Checklist

Last Updated: 2026-03-19

## Summary
- **Previous best CV Brier**: 0.1686 (run `final-best-v5`, config `tuned-v5.yaml`)
- **New best CV Brier**: 0.1674 (run `v6-final-bundle`, config `tuned-v6.yaml`)
- **Target**: < 0.165 after full bundle + Optuna re-tune
- **Dependencies**: `catboost` must be installed before Phase 4

---

## Phase 1: EloFeatures

- [x] **Implement `EloFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); iterate `m_compact`/`w_compact` sorted by `DayNum` within each season; initialize all teams to Elo=1500 at season start; update using `K_eff = 20 * ln(min(|margin|, 20) + 1)`; only include `DayNum ≤ 132`; snapshot final Elo per team; produce `t1_elo_diff` and `t1_elo_winrate_diff` (`1 / (1 + 10^(-elo_diff/400))`); Women's pairs use `w_compact`, zero-fill if team missing
- [x] **Register `EloFeatures` in `build_features()`** — add conditional block for `use_elo` in [src/feature_builder.py](../../src/feature_builder.py)
- [x] **Add `use_elo: true` to configs** — [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
- [x] **Run isolated Elo ablation** — CV Brier: **0.1680** (improves vs baseline 0.1686 ✅)

---

## Phase 2: PythagoreanFeatures

- [x] **Implement `PythagoreanFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); aggregate `WScore`/`LScore` from `m_compact`/`w_compact` (`DayNum ≤ 132`) into per-team PF and PA totals; compute `pyth_exp = PF^11.5 / (PF^11.5 + PA^11.5)`; produce `pyth_exp_diff`; Women's uses `w_compact`
- [x] **Register `PythagoreanFeatures` in `build_features()`** — add conditional block for `use_pythagorean`
- [x] **Add `use_pythagorean: true` to configs** — [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
- [x] **Run isolated Pythagorean ablation** — CV Brier: **0.1685** (marginal improvement vs 0.1686 ✅; included in bundle)

---

## Phase 3: SeedMatchupFeatures

- [x] **Implement `SeedMatchupFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); build `{(s1, s2): win_rate}` lookup from `m_tourney_compact` + `m_seeds` for all `Season < S`; convert seed strings (e.g., `"W01"`) to integer seed number; enforce `s1 ≤ s2` canonical ordering; `win_rate = W_wins / (W_wins + L_wins)` where W is lower seed number; for Women's pairs use `w_tourney_compact` + `w_seeds`, fall back to Men's lookup if matchup count < 3; default fill 0.5 for unseen pairs; produce `seed_matchup_hist_rate`
- [x] **Register `SeedMatchupFeatures` in `build_features()`** — add conditional block for `use_seed_matchup`
- [x] **Add `use_seed_matchup: true` to configs** — flags added; `use_seed_matchup: false` in final bundle (no improvement)
- [x] **Run isolated SeedMatchup ablation** — CV Brier: **0.1691** (no improvement vs 0.1686 ❌; disabled in bundle)

---

## Phase 4: CatBoost Ensemble Blend

- [x] **Install CatBoost** — `pip install catboost` and add `catboost` to [requirements.txt](../../requirements.txt)
- [x] **Add CatBoost to CV loop** — in [src/model.py](../../src/model.py): when `use_catboost_blend: true`, train `CatBoostClassifier(iterations=300, learning_rate=0.05, depth=4, loss_function='Logloss', verbose=0, random_seed=cfg_seed)` on each fold's training data alongside LightGBM; collect OOF predicted probabilities from both models
- [x] **Add blend weight config params** — add `use_catboost_blend: false`, `catboost_weight: 0.2` to [configs/baseline.yaml](../../configs/baseline.yaml); final blend = `lgbm_weight * lgbm_pred + catboost_weight * cat_pred + (1 - lgbm_weight - catboost_weight) * lr_pred`
- [x] **Update `src/submitter.py`** — when `use_catboost_blend` enabled, call `final_catboost.predict_proba()`, apply blend weights alongside existing LightGBM + LR blend
- [x] **Run isolated CatBoost ablation** — CV Brier: **0.1688** (no improvement vs 0.1686 ❌; disabled in bundle)
- [x] **Tune CatBoost weight** — tested `catboost_weight=0.2`; no improvement found — CatBoost blend not included in final config

---

## Phase 5: Bundle + Optuna Re-tune

- [x] **Enable all validated features** — `use_elo: true`, `use_pythagorean: true` in `tuned-v5.yaml`; bundle run CV Brier: **0.1678** (`v6-bundle`)
- [x] **Run Optuna with new feature space** — 100 trials on `tuned-v5.yaml`; best CV Brier: **0.1674**; saved to `configs/tuned-v6.yaml`
- [x] **Final ensemble run** — `v6-final-bundle` with `tuned-v6.yaml`: CV Brier **0.1674** ✅ new best

---

## Implementation Order
1. Phase 1 (EloFeatures) — highest expected impact, do first
2. Phase 2 (PythagoreanFeatures) — quick to implement; ablation decides fate
3. Phase 3 (SeedMatchupFeatures) — slightly more complex lookup logic
4. Phase 4 (CatBoost) — independent of feature phases; can be done in parallel with Phase 2/3
5. Phase 5 (Bundle + Optuna) — last, depends on all prior ablation results

## Acceptance Criteria
Each feature task is done when:
- **Testable**: Ablation run recorded in `run_history.jsonl` with a note matching `ablation-*`
- **Atomic**: Each phase can be run independently with `use_X: false` for others
- **Leakage-free**: Elo uses `DayNum ≤ 132`; SeedMatchup uses `Season < S`; Pythagorean uses `DayNum ≤ 132`
- **Zero-fill safe**: Women's teams with missing data produce 0.0 diffs, not NaN
