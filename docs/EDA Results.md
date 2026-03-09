# NCAA Basketball 2026 – EDA Results

**Generated:** March 2, 2026  
**Source notebook:** `ncaa_eda.ipynb`  
**Competition:** March Machine Learning Mania 2026 (Kaggle)  
**Task:** Predict P(lower TeamID beats higher TeamID) for every possible NCAA Tournament matchup  
**Metric:** Brier Score (lower = better)

---

## 1. Dataset Inventory

All 11 files contain **zero null values**.

| File | Rows | Cols | Memory (MB) |
|---|---|---|---|
| M Regular Season | 122,775 | 34 | 38.55 |
| M NCAA Tourney | 1,449 | 34 | 0.46 |
| M Seeds | 2,626 | 3 | 0.18 |
| M Teams | 381 | 4 | 0.03 |
| M Seasons | 42 | 6 | 0.01 |
| W Regular Season | 85,505 | 34 | 26.85 |
| W NCAA Tourney | 961 | 34 | 0.30 |
| W Seeds | 1,744 | 3 | 0.12 |
| W Teams | 379 | 2 | 0.03 |
| Massey Ordinals | 5,761,702 | 5 | 483.63 |
| Submission Stage 1 | 519,144 | 2 | 36.86 |

---

## 2. Sanity Checks

| File | Duplicates | Constant cols | Near-constant cols |
|---|---|---|---|
| M Regular Season | 0 | 0 | 34 |
| M NCAA Tourney | 0 | 1 | 3 |

**Season coverage:**
- M Regular Season: 2003–2026
- M NCAA Tourney: 2003–2025 (2026 not yet played)
- M Seeds: 1985–2025
- Massey Ordinals: 2003–2026

---

## 3. Column Structure (M Regular Season / M NCAA Tourney)

34 columns split into 4 groups:

| Group | Columns | Dtype |
|---|---|---|
| Game identifiers (6) | Season, DayNum, WTeamID, LTeamID, WLoc, NumOT | int64 / str |
| Scores (2) | WScore, LScore | int64 |
| Winner box score (13) | WFGM, WFGA, WFGM3, WFGA3, WFTM, WFTA, WOR, WDR, WAst, WTO, WStl, WBlk, WPF | int64 |
| Loser box score (13) | LFGM, LFGA, LFGM3, LFGA3, LFTM, LFTA, LOR, LDR, LAst, LTO, LStl, LBlk, LPF | int64 |

---

## 4. Missing Values

**No nulls detected in any file.** All 11 datasets are complete.

---

## 5. Tournament Score Margins (Men's, 2003–2025)

| Statistic | Value |
|---|---|
| Games | 1,449 |
| Mean margin | 11.7 pts |
| Median margin | **10.0 pts** |
| Std dev | 8.7 pts |
| Min | 1 pt |
| Max | 56 pts |
| 25th pct | 5 pts |
| 75th pct | 17 pts |

**Notable breakdowns:**
- 1-point games (closest possible): **76 games**
- Decided by ≤5 pts (close games): **419 games (28.9%)**
- Blowouts ≥25 pts: **132 games (9.1%)**
- OT rare: max 2 OT periods in tournament (vs 6 in regular season)

Tourney margins are tighter than the regular season (no blowouts against weak non-D1 opponents).

---

## 6. Seed Analysis

Seeds (1–16) are the strongest single predictor of tournament outcome.

### 6.1 Win Rate by Seed (historical, all rounds, 2003–2025)

| Seed | Wins | Total Games | Win Rate |
|---|---|---|---|
| 1 | 290 | 363 | **79.9%** |
| 2 | 199 | 285 | 69.8% |
| 3 | 174 | 259 | 67.2% |
| 4 | 138 | 225 | 61.3% |
| 5 | 102 | 190 | 53.7% |
| 6 | 74 | 162 | 45.7% |
| 7 | 84 | 171 | 49.1% |
| 8 | 62 | 150 | 41.3% |
| 9 | 56 | 144 | 38.9% |
| 10 | 50 | 139 | 36.0% |
| 11 | 88 | 196 | 44.9% |
| 12 | 49 | 141 | 34.8% |
| 13 | 22 | 111 | 19.8% |
| 14 | 11 | 100 | 11.0% |
| 15 | 12 | 100 | **12.0%** |
| 16 | 38 | 162 | 23.5% |

> Seeds 5–8 cross the 50% win-rate threshold — these are the competitive tiers where upsets concentrate.

### 6.2 First-Round Upset Rates

| Matchup | Games | Higher Seed WR% | Upsets | Upset% |
|---|---|---|---|---|
| 1 vs 16 | 88 | 97.7% | 2 | **2.3%** |
| 2 vs 15 | 88 | 92.0% | 7 | 8.0% |
| 3 vs 14 | 88 | 88.6% | 10 | 11.4% |
| 4 vs 13 | 88 | 79.5% | 18 | 20.5% |
| 5 vs 12 | 88 | 61.4% | 34 | **38.6%** |
| 6 vs 11 | 88 | 55.7% | 39 | **44.3%** |
| 7 vs 10 | 87 | 62.1% | 33 | 37.9% |
| 8 vs 9 | 88 | 50.0% | 44 | **50.0%** |

Key takeaways:
- **8 vs 9 is a coin flip** — equal upset probability historically
- **6 vs 11** has the highest upset rate for a theoretically "favored" matchup (44.3%)
- **1 seeds have lost only twice** since 2003 (Virginia in 2018, UMBC)

---

## 7. Box Score Descriptive Statistics

At team-game level (both winners and losers combined, 245,550 observations):

| Stat | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Score | 70.1 | 12.5 | 20 | 70 | 149 |
| FGM | 24.7 | 4.9 | 6 | 24 | 57 |
| FGA | 56.4 | 7.5 | 26 | 56 | 106 |
| FGM3 | 6.8 | 3.0 | 0 | 7 | 26 |
| FGA3 | 19.9 | 6.1 | 1 | 19 | 59 |
| FTM | 13.9 | 6.1 | 0 | 13 | 50 |
| FTA | 19.9 | 7.9 | 0 | 19 | 67 |
| OR | 10.4 | 4.2 | 0 | 10 | 38 |
| DR | 23.6 | 5.1 | 4 | 23 | 54 |
| Ast | 13.1 | 4.4 | 0 | 13 | 41 |
| TO | 13.2 | 4.3 | 0 | 13 | 41 |
| Stl | 6.5 | 3.0 | 0 | 6 | 26 |
| Blk | 3.3 | 2.3 | 0 | 3 | 21 |
| PF | 18.2 | 4.5 | 3 | 18 | 45 |

---

## 8. Winner vs Loser Box Score Differences (Regular Season)

Positive = winners have more; Negative = winners have less.

| Stat | Loser Avg | Winner Avg | Diff | Diff% |
|---|---|---|---|---|
| Blk | 2.87 | 3.78 | +0.91 | **+31.5%** |
| FTM | 12.12 | 15.75 | +3.63 | +30.0% |
| Ast | 11.43 | 14.73 | +3.30 | +28.9% |
| FTA | 17.77 | 22.00 | +4.24 | +23.8% |
| Score | 64.06 | 76.08 | +12.02 | +18.8% |
| DR | 21.58 | 25.60 | +4.02 | +18.6% |
| FGM3 | 6.25 | 7.40 | +1.15 | +18.4% |
| Stl | 6.01 | 6.98 | +0.98 | +16.2% |
| FGM | 22.85 | 26.47 | +3.62 | +15.8% |
| OR | 10.39 | 10.32 | -0.07 | **-0.7%** |
| FGA | 56.86 | 55.86 | -1.00 | -1.8% |
| FGA3 | 20.29 | 19.47 | -0.81 | -4.0% |
| TO | 13.80 | 12.49 | -1.31 | -9.5% |
| PF | 19.27 | 17.15 | -2.12 | **-11.0%** |

Insight: Winners attempt **fewer** 3-pointers and field goals overall but **make more** — it's efficiency, not volume, that distinguishes winners.

---

## 9. Correlation Analysis (Box Score → Win)

Top features correlated with winning at the individual game level (Pearson r):

| Feature | r |
|---|---|
| Score | +0.481 |
| DR (defensive rebounds) | +0.393 |
| Ast | +0.374 |
| FGM | +0.371 |
| FTM | +0.298 |
| FTA | +0.268 |
| **PF** | **-0.237** |
| Blk | +0.200 |
| FGM3 | +0.190 |
| Stl | +0.164 |

Notable pairs within box score:
- FTA ↔ FTM: r = **0.93** (near-perfect, expected)
- FGM3 ↔ FGA3: r = 0.70
- Score ↔ FGM: r = 0.86
- Ast ↔ FGM: r = 0.64

---

## 10. Team-Season Efficiency Features

Feature table built from regular season data (372 teams × 24 seasons = 8,346 rows):

### Correlation with Season Win Rate (Pearson r)

| Feature | r |
|---|---|
| fg_pct (FG%) | **+0.658** |
| avg_score | +0.584 |
| avg_ast | +0.531 |
| fg3_pct (3P%) | +0.447 |
| **to_ratio** | **-0.392** |
| reb (total rebounds) | +0.374 |
| **avg_to** | **-0.353** |
| avg_blk | +0.330 |
| ft_pct | +0.266 |
| avg_stl | +0.224 |
| avg_fga | +0.137 |

Key finding: **Field goal percentage** is the best team-level predictor of win rate (+0.658). **Turnover ratio** is the strongest *negative* predictor (-0.392).

---

## 11. Massey Ordinals – Pre-Tournament Rankings

| Property | Value |
|---|---|
| Total rows | 5,761,702 |
| Season range | 2003–2026 |
| Unique ranking systems | **196** |
| Systems at DayNum=133 | **181** |
| Teams ranked (2026, DayNum=133) | 364 |
| RankingDayNum range | 0–133 |

### Top 20 Systems by Coverage (at DayNum=133, all seasons)

| System | Rows |
|---|---|
| MOR | 7,627 |
| WLK | 7,624 |
| POM | 7,624 |
| DOL | 7,623 |
| COL | 7,622 |
| BIH | 7,280 |
| WOL | 6,918 |
| RTH | 6,918 |
| SAG | 6,901 |
| DOK | 6,644 |
| WIL | 6,639 |
| SEL | 6,575 |
| RPI | 6,562 |
| WOB | 6,547 |
| DUN | 6,269 |
| MAS | 6,269 |
| REW | 5,974 |
| PGH | 5,967 |
| LMC | 5,627 |
| DCI | 5,626 |

> System count per season has grown from ~34 (2003) to ~75 (2017) and settled around 55–65 in recent years.

### 11.1 Ranking System Predictive Accuracy

Using pre-tournament snapshot (DayNum=133) to predict historical tourney winners:

| System | Games with both ranks | Better-ranked team won |
|---|---|---|
| POM (KenPom) | 1,449 | **71.4%** |
| MAS (Massey) | 1,193 | 70.6% |
| SAG (Sagarin) | 1,315 | 70.5% |
| RPI | 1,249 | 69.4% |

All four systems outperform the naive 50% baseline by ~20 percentage points.

---

## 12. Seed-Only Logistic Regression Baseline

A logistic regression using only seed differential (T1_seed − T2_seed) as the single feature, evaluated via 5-fold cross-validation on all 1,449 historical tournament games (2003–2025):

| Metric | Value |
|---|---|
| **Brier Score** | **0.1930** |
| Naive 0.5 baseline Brier | 0.2500 |
| Improvement over naive | -22.8% |
| Log Loss | 0.5657 |

> Any model that beats **0.1930 Brier** is adding value beyond seed information alone.

---

## 13. Men's vs Women's Comparison

| Stat | Men (2003–2026) | Women (2010–2026) |
|---|---|---|
| Regular season games | 122,775 | 85,505 |
| Tournament games | 1,449 | 961 |
| Seasons (detailed) | 24 | 17 |
| Winner avg score | 76.1 | 71.8 |
| Loser avg score | 64.1 | 57.3 |
| **Avg margin** | **12.0 pts** | **14.5 pts** |
| 3PA / FGA (winners) | 34.9% | 30.7% |
| Winner OR | 10.3 | 12.0 |
| Loser OR | 10.4 | 11.2 |

Key differences:
- Women's games have **larger average margins** (+2.5 pts) — outcomes are more predictable
- Men rely more on **3-point shooting** (34.9% vs 30.7% of attempts)
- Women have more **offensive rebounds** per game
- Women's detailed data starts 7 years later (2010 vs 2003)

---

## 14. Outlier Detection (Regular Season)

IQR-based outlier counts for key score columns:

| Column | IQR Outliers |
|---|---|
| Winner Score | 1,228 |
| Loser Score | 1,319 |
| Margin | 4,795 |

### 5 Biggest Blowouts (Regular Season)

| Season | WTeamID | W Score | LTeamID | L Score | **Margin** |
|---|---|---|---|---|---|
| 2020 | 1428 | 143 | 1290 | 49 | **94** |
| 2021 | 1116 | 142 | 1290 | 62 | 80 |
| 2010 | 1397 | 124 | 1421 | 49 | 75 |
| 2007 | 1401 | 101 | 1212 | 27 | 74 |
| 2014 | 1256 | 126 | 1255 | 52 | 74 |

> Regular season includes games vs weak non-D1 opponents — these extreme outliers reflect scheduling mismatches, not tournament-relevant performance. Filter accordingly.

---

## 15. Leakage & Risk Checklist

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| 1 | Use post-Selection Sunday data | 🔴 Critical | Only use DayNum ≤ 132 for regular-season features; Massey at DayNum=133 only |
| 2 | 2026 data not final (through Feb 4) | 🔴 Critical | Re-download and re-run after regular season ends before final submission |
| 3 | TeamID ordering in submission | 🔴 Critical | Submission ID is `SSSS_lowerID_higherID` — always sort pair before computing diff |
| 4 | Women's data starts later | 🟡 Medium | Handle missing seasons; consider separate modeling or gender flag |
| 5 | Conference tourney games after DayNum 132 | 🟡 Medium | Exclude from regular-season feature windows |
| 6 | Team strength changes year-to-year | 🟡 Medium | Weight recent games more heavily in feature computation |
| 7 | Massey system count varies by season | 🟡 Medium | Use mean/std across all available systems; don't require specific system |
| 8 | TeamID bias | 🟢 None found | Pearson r(TeamID, Won) ≈ NaN (pool too stable) — no ordering bias |

---

## 16. Feature Engineering Roadmap

| Feature | Type | Source | Priority | Notes |
|---|---|---|---|---|
| SeedNum (T1, T2) | ordinal | MNCAATourneySeeds | 🔴 HIGH | Strongest single predictor |
| SeedDiff (T1−T2) | numeric | Derived | 🔴 HIGH | Even stronger as differential |
| Pre-tourney Massey rank (POM) | numeric | MMasseyOrdinals d=133 | 🔴 HIGH | KenPom – best predictive accuracy (71.4%) |
| Pre-tourney Massey rank (MAS) | numeric | MMasseyOrdinals d=133 | 🔴 HIGH | Strongest coverage |
| Pre-tourney Massey rank (SAG) | numeric | MMasseyOrdinals d=133 | 🔴 HIGH | Sagarin ratings |
| Massey mean rank (all systems) | numeric | MMasseyOrdinals d=133 | 🔴 HIGH | Ensemble of 181 systems |
| Massey rank std (all systems) | numeric | MMasseyOrdinals d=133 | 🟡 MEDIUM | Measures uncertainty / disagreement |
| avg win rate (season) | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | Season-level W/L% |
| fg_pct | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | Strongest box-score predictor (r=0.658) |
| avg_score | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | Offensive output (r=0.584) |
| avg_ast | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | r=0.531 with win rate |
| fg3_pct | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | 3-point efficiency |
| to_ratio | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | Strongest negative predictor (r=-0.392) |
| reb (total rebounds) | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | r=0.374 |
| avg_margin (season) | numeric | MRegularSeasonDetailed | 🟡 MEDIUM | Combined offense+defense |
| avg_or | numeric | MRegularSeasonDetailed | 🟢 LOW | Second-chance pts |
| Conference strength | categorical | MTeamConferences | 🟢 LOW | Target-encode on historical win rates |
| Coach tenure / experience | numeric | MTeamCoaches | 🟢 LOW | Hard to quantify |
| Gender flag | binary | Derived | 🟡 MEDIUM | Different stat scales M vs W |

---

## 17. Key Takeaways

1. **Seed is the strongest standalone predictor.** Seed-only logistic regression achieves **Brier = 0.193** vs 0.250 naive baseline — beat this to demonstrate model value.

2. **No missing data anywhere.** All 11 core files are complete — no imputation needed.

3. **Massey rankings add substantial predictive power.** POM correctly predicted 71.4% of historical tourney winners using only pre-tournament ordinal rank differential.

4. **8 vs 9 matchup is statistically a coin flip** (50/50 over 88 games). 6 vs 11 is the biggest true upset opportunity (44.3%).

5. **FG% is the best team-level predictor** of win rate (Pearson r = 0.658). Turnover ratio is the best negative predictor (r = -0.392).

6. **Winners attempt fewer shots but make more** — efficiency > volume. Winners also have 31.5% more blocks and 30% more made free throws.

7. **Women's games have larger margins** (14.5 pts vs 12.0 pts avg) making them more predictable, but data starts 7 years later.

8. **Scoring trends:** 3-point attempts nearly doubled from 2003 to 2026; total scoring rose through ~2012 then plateaued.

9. **Massey covers 196 systems with 181 available pre-tournament.** Always use the ensemble mean (not any single system) to handle coverage gaps by season.

10. **519,144 submission pairs** across Stage 1 — feature computation must be vectorized efficiently.
