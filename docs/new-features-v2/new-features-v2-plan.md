# New Features V2 Implementation Plan

## Overview
Add three new feature groups (Elo ratings, Pythagorean win expectation, seed-pair historical matchup rate) and a CatBoost ensemble blend to push CV Brier below 0.1686. Each feature is introduced as an isolated ablation first before being bundled, following the established pattern of guarded per-season `transform()` classes registered in `build_features()`. Elo resets each season. CatBoost is added as an optional blend alongside the existing LightGBM+LR ensemble.

## Goals
1. Add `EloFeatures` with margin-adjusted Elo ratings, season-reset, producing `t1_elo_diff` and `t1_elo_winrate_diff`
2. Add `PythagoreanFeatures` producing `pyth_exp_diff` and validate it adds signal over existing efficiency features via isolated ablation
3. Add `SeedMatchupFeatures` producing `seed_matchup_hist_rate` from historical tournament seed-pair outcomes
4. Add CatBoost as a third model in the ensemble alongside LightGBM + LogisticRegression
5. Re-tune hyperparameters with new features via Optuna, saving `configs/tuned-v6.yaml`

## Non-Goals
- Multi-year Elo carry-forward (season reset chosen)
- Opponent-adjusted iterative efficiency (full KenPom-style iteration)
- Gender-split model routing (already trialed, net-negative)
- New data sources outside the existing DataBundle

## Implementation Steps

### Phase 1: EloFeatures (Highest Priority)
1. Add `EloFeatures` class to [src/feature_builder.py](../../src/feature_builder.py) — iterate `m_compact`/`w_compact` rows sorted by `DayNum` within each season; update winner/loser Elo using margin-adjusted K-factor (K=20, margin multiplier = `ln(abs(margin)+1)`, cap at 20 pts); only include games with `DayNum ≤ 132`; snapshot final Elo per team at end of regular season; produce `t1_elo_diff` and `t1_elo_winrate_diff` (Elo-implied win probability = `1 / (1 + 10^(-elo_diff/400))`); Women's pairs use `w_compact`, zero-fill if missing
2. Register `EloFeatures` in `build_features()` under `use_elo` flag
3. Add `use_elo: true` to [configs/baseline.yaml](../../configs/baseline.yaml) and [configs/tuned-v5.yaml](../../configs/tuned-v5.yaml)
4. Run isolated ablation: `python run_pipeline.py --config configs/tuned-v5.yaml --note "ablation-elo"` — record CV Brier

### Phase 2: PythagoreanFeatures (Isolated Ablation)
1. Add `PythagoreanFeatures` class to [src/feature_builder.py](../../src/feature_builder.py) — aggregate seasonal `WScore`/`LScore` from `m_compact`/`w_compact` (DayNum ≤ 132) into per-team points-for and points-against totals; compute $\hat{W} = PF^{11.5} / (PF^{11.5} + PA^{11.5})$; produce `pyth_exp_diff`; Women's uses `w_compact`
2. Register under `use_pythagorean` flag; add to config files
3. Run isolated ablation with only `use_pythagorean: true` added to best config — if Brier improves keep, otherwise disable in final bundle

### Phase 3: SeedMatchupFeatures
1. Add `SeedMatchupFeatures` class to [src/feature_builder.py](../../src/feature_builder.py) — build lookup `{(s1, s2): win_rate}` from `m_tourney_compact` + `m_seeds` for all seasons `< S`; enforce canonical `s1 < s2` ordering; for each pair look up `P(lower_seed beats higher_seed)` from historical counts; produce `seed_matchup_hist_rate`; Women's pairs use `w_tourney_compact` + `w_seeds` (fall back to Men's lookup if insufficient Women's history)
2. Register under `use_seed_matchup` flag; add to config files
3. Run isolated ablation — verify it adds signal independent of `seed_diff`

### Phase 4: CatBoost Ensemble Blend
1. Install CatBoost: `pip install catboost` and add to [requirements.txt](../../requirements.txt)
2. Add `use_catboost_blend: false` flag to [configs/baseline.yaml](../../configs/baseline.yaml); when enabled, train a `CatBoostClassifier` (same features, `iterations=300`, `learning_rate=0.05`, `depth=4`, `loss_function=Logloss`, `verbose=0`) in parallel within the CV loop in [src/model.py](../../src/model.py); collect OOF predictions from LightGBM and CatBoost; final model = weighted blend of LightGBM + CatBoost + LR (configurable weights)
3. Update [src/submitter.py](../../src/submitter.py) to call both final models and apply blend weights at inference

### Phase 5: Bundle + Re-tune
1. Enable all validated features (Elo + whichever of Pythagorean/SeedMatchup improved in isolation) in a combined run — record vs individual ablations
2. Run Optuna on `optuna_tune.py` with new features active (300 trials), saving `configs/tuned-v6.yaml`
3. Final run with ensemble: `python run_pipeline.py --config configs/tuned-v6.yaml --note "v6-final-bundle"`

## Success Criteria
1. CV Brier improves below 0.1680 after Phase 1 (Elo alone)
2. CV Brier improves below 0.165 after full bundle + Optuna re-tune
3. Each isolated ablation run vs best config, confirm Brier direction before bundling
4. No leakage: Elo uses only `DayNum ≤ 132`; SeedMatchup uses strict `Season < S`

## Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Pythagorean redundant with `net_eff_diff` | Medium | Isolated ablation gate — drop if no improvement |
| SeedMatchup sparse for early seasons (few historical matchups) | Low | Fall back to `seed_diff` via NaN fill with 0 |
| CatBoost training time | Low | `verbose=0`, `iterations=300`; user confirmed speed not a concern |
| Elo within-season cold start (early games have no prior) | Low | Pre-initialize all teams to 1500 at season start; acceptable noise for early games |
