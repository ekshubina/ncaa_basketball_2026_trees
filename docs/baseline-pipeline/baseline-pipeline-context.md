# Baseline Pipeline Context & References

## Key Files

### Existing Code to Modify
| File | Purpose | Changes Needed |
|------|---------|----------------|
| *(none — src/ is empty)* | — | — |

### New Files to Create
| File | Purpose |
|------|---------|
| [requirements.txt](../../requirements.txt) | Pin all Python dependencies |
| [configs/baseline.yaml](../../configs/baseline.yaml) | All pipeline knobs: paths, feature flags, hyperparameters, CV settings |
| [src/data_loader.py](../../src/data_loader.py) | `load_data(config) -> DataBundle` — reads all CSVs into a keyed dict |
| [src/feature_builder.py](../../src/feature_builder.py) | Four feature-group classes + `build_features()` top-level function |
| [src/model.py](../../src/model.py) | `train_and_evaluate()` — LightGBM + 5-fold stratified CV |
| [src/submitter.py](../../src/submitter.py) | `write_submission()` — inference + CSV output |
| [run_pipeline.py](../../run_pipeline.py) | Thin orchestrator tying all stages together |

### Reference Implementations
| File | Relevance |
|------|-----------|
| [docs/system-design-baseline-pipeline.md](../system-design-baseline-pipeline.md) | Canonical architecture, component contracts, data flow, directory layout |
| [docs/tourney-history-features/tourney-history-features-plan.md](../tourney-history-features/tourney-history-features-plan.md) | Detailed spec for `TourneyHistoryFeatures` and `CoachHistoryFeatures` |
| [docs/tourney-history-features/tourney-history-features-tasks.md](../tourney-history-features/tourney-history-features-tasks.md) | Verified CV Brier = 0.1738 with tourney history features; 8 diff columns |

### Data Files (in `data/`)
| File | Used By |
|------|---------|
| `MRegularSeasonDetailedResults.csv` | `BoxScoreFeatures` — FG%, assist rate, turnover ratio, net points (DayNum ≤ 132) |
| `WRegularSeasonDetailedResults.csv` | `BoxScoreFeatures` (Women's) |
| `MMasseyOrdinals.csv` | `MasseyFeatures` — snapshot at RankingDayNum = 133 |
| `MNCAATourneySeeds.csv`, `WNCAATourneySeeds.csv` | `SeedFeatures` |
| `MNCAATourneyCompactResults.csv`, `WNCAATourneyCompactResults.csv` | Training labels + `TourneyHistoryFeatures` |
| `MTeamCoaches.csv` | `CoachHistoryFeatures` (Men's only) |
| `SampleSubmissionStage1.csv`, `SampleSubmissionStage2.csv` | Inference pair list in `submitter.py` |

---

## Architecture Decisions

### Decision 1: Stub-First Development
- **Context**: Pipeline has 4 interdependent modules; partial implementations cause silent failures.
- **Decision**: Every public function/method starts with `raise NotImplementedError(f"{name} is not yet implemented")` before any logic is written.
- **Rationale**: Guarantees loud failures at the exact unimplemented callsite rather than downstream data corruption.
- **Alternatives Considered**: `pass` stubs (rejected — silently return `None` and cause confusing downstream errors).

### Decision 2: Symmetric Training Pairs
- **Context**: Each tournament game has a winner and loser; submission format requires predictions for all ordered pairs.
- **Decision**: For each historical game, create two rows: `(winner_id, loser_id, label=1)` and `(loser_id, winner_id, label=0)`, ensuring lower ID is always team1 to match Kaggle format.
- **Rationale**: Balanced classes; consistent with submission pair ordering.
- **Alternatives Considered**: Single row per game with random team ordering (rejected — inconsistency with inference ordering).

### Decision 3: Shared Men + Women Model
- **Context**: Separate models double complexity; shared model benefits from more data.
- **Decision**: Baseline uses one `LGBMClassifier` with a `gender` binary feature (`0=Men, 1=Women`).
- **Rationale**: Simpler baseline; `model.split_gender` config flag allows easy A/B comparison later.
- **Alternatives Considered**: Two separate models (deferred to config toggle if CV scores diverge).

### Decision 4: `seed_bucket` Stratification
- **Context**: Standard KFold may place all high-seed matchups in one fold.
- **Decision**: Stratify on `seed_bucket = (t1_seed // 4)` so each fold sees all seed tiers.
- **Rationale**: More reliable CV estimates; matches tournament bracket structure.

### Decision 5: Coach Features — Women's Handling
- **Context**: `WTeamCoaches` data does not exist in the dataset.
- **Decision**: `CoachHistoryFeatures.transform()` detects Women's pairs (by season/team ID range) and returns zeros for those rows.
- **Rationale**: Avoids crash; zeros are neutral and won't distort predictions.

---

## Dependencies

### Internal Dependencies
- `DataBundle`: `dict[str, pd.DataFrame]` — passed from `data_loader` to `feature_builder`
- `FeatureMatrix`: `pd.DataFrame` with columns `(ID, Season, T1TeamID, T2TeamID, *features, label)` — passed from `feature_builder` to `model`

### External Dependencies
- `lightgbm >= 4.0`: `LGBMClassifier`
- `pandas >= 2.0`: CSV reads, DataFrame ops
- `numpy >= 1.26`: numerical ops
- `scikit-learn >= 1.4`: `StratifiedKFold`, `brier_score_loss`
- `pyyaml >= 6.0`: config parsing
- `pyarrow >= 15.0`: optional parquet cache

---

## Related Documentation
- [docs/system-design-baseline-pipeline.md](../system-design-baseline-pipeline.md): Full architecture spec
- [docs/tourney-history-features/tourney-history-features-plan.md](../tourney-history-features/tourney-history-features-plan.md): TourneyHistoryFeatures + CoachHistoryFeatures spec
- [docs/EDA Results.md](../EDA%20Results.md): Dataset characteristics informing feature choices
- [docs/Overview.md](../Overview.md): Project overview and competition context

## Open Questions
1. Should `MasseyOrdinals` be filtered to specific ranking systems or use all available systems?
2. What is the exact `DayNum` cutoff behaviour for games played exactly on day 132 — inclusive or exclusive?
3. Should the leakage guard be a runtime assertion, a unit test, or both?
