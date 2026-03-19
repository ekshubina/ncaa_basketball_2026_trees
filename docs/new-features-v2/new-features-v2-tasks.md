# New Features V2 — Task Checklist

Last Updated: 2026-03-19

## Summary
- **Current best CV Brier**: 0.1686 (run `final-best-v5`, config `tuned-v5.yaml`)
- **Target**: < 0.165 after full bundle + Optuna re-tune
- **Dependencies**: `catboost` must be installed before Phase 4

---

## Phase 1: EloFeatures

- [ ] **Implement `EloFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); iterate `m_compact`/`w_compact` sorted by `DayNum` within each season; initialize all teams to Elo=1500 at season start; update using `K_eff = 20 * ln(min(|margin|, 20) + 1)`; only include `DayNum ≤ 132`; snapshot final Elo per team; produce `t1_elo_diff` and `t1_elo_winrate_diff` (`1 / (1 + 10^(-elo_diff/400))`); Women's pairs use `w_compact`, zero-fill if team missing
- [ ] **Register `EloFeatures` in `build_features()`** — add conditional block for `use_elo` in [src/feature_builder.py](../../src/feature_builder.py)
- [ ] **Add `use_elo: true` to configs** — [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
- [ ] **Run isolated Elo ablation** — `python run_pipeline.py --config configs/tuned-v5.yaml --note "ablation-elo"` — target CV Brier < 0.1680

---

## Phase 2: PythagoreanFeatures

- [ ] **Implement `PythagoreanFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); aggregate `WScore`/`LScore` from `m_compact`/`w_compact` (`DayNum ≤ 132`) into per-team PF and PA totals; compute `pyth_exp = PF^11.5 / (PF^11.5 + PA^11.5)`; produce `pyth_exp_diff`; Women's uses `w_compact`
- [ ] **Register `PythagoreanFeatures` in `build_features()`** — add conditional block for `use_pythagorean`
- [ ] **Add `use_pythagorean: true` to configs** — [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
- [ ] **Run isolated Pythagorean ablation** — `python run_pipeline.py --config configs/tuned-v5.yaml --note "ablation-pythagorean"` — keep only if CV Brier improves vs best; disable in final bundle otherwise

---

## Phase 3: SeedMatchupFeatures

- [ ] **Implement `SeedMatchupFeatures` class** — add to [src/feature_builder.py](../../src/feature_builder.py); build `{(s1, s2): win_rate}` lookup from `m_tourney_compact` + `m_seeds` for all `Season < S`; convert seed strings (e.g., `"W01"`) to integer seed number; enforce `s1 ≤ s2` canonical ordering; `win_rate = W_wins / (W_wins + L_wins)` where W is lower seed number; for Women's pairs use `w_tourney_compact` + `w_seeds`, fall back to Men's lookup if matchup count < 3; default fill 0.5 for unseen pairs; produce `seed_matchup_hist_rate`
- [ ] **Register `SeedMatchupFeatures` in `build_features()`** — add conditional block for `use_seed_matchup`
- [ ] **Add `use_seed_matchup: true` to configs** — [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
- [ ] **Run isolated SeedMatchup ablation** — `python run_pipeline.py --config configs/tuned-v5.yaml --note "ablation-seed-matchup"` — confirm adds signal independent of `seed_diff`

---

## Phase 4: CatBoost Ensemble Blend

- [ ] **Install CatBoost** — `pip install catboost` and add `catboost` to [requirements.txt](../../requirements.txt)
- [ ] **Add CatBoost to CV loop** — in [src/model.py](../../src/model.py): when `use_catboost_blend: true`, train `CatBoostClassifier(iterations=300, learning_rate=0.05, depth=4, loss_function='Logloss', verbose=0, random_seed=cfg_seed)` on each fold's training data alongside LightGBM; collect OOF predicted probabilities from both models
- [ ] **Add blend weight config params** — add `use_catboost_blend: false`, `catboost_weight: 0.2` to [configs/baseline.yaml](../../configs/baseline.yaml); final blend = `lgbm_weight * lgbm_pred + catboost_weight * cat_pred + (1 - lgbm_weight - catboost_weight) * lr_pred`
- [ ] **Update `src/submitter.py`** — when `use_catboost_blend` enabled, call `final_catboost.predict_proba()`, apply blend weights alongside existing LightGBM + LR blend
- [ ] **Run isolated CatBoost ablation** — `python run_pipeline.py --config configs/tuned-v5.yaml --note "ablation-catboost-blend"` with `use_catboost_blend: true`
- [ ] **Tune CatBoost weight** — try `catboost_weight` in [0.1, 0.15, 0.2, 0.25, 0.3]; record best

---

## Phase 5: Bundle + Optuna Re-tune

- [ ] **Enable all validated features** — set `use_elo: true` + any Phase 2/3 features that improved in isolation in `tuned-v5.yaml`; run bundle: `python run_pipeline.py --config configs/tuned-v5.yaml --note "v6-bundle"`
- [ ] **Run Optuna with new feature space** — run `python optuna_tune.py` (300 trials) with all new features enabled; save output to `configs/tuned-v6.yaml`
- [ ] **Final ensemble run** — `python run_pipeline.py --config configs/tuned-v6.yaml --note "v6-final-bundle"`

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
