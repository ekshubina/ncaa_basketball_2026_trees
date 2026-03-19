"""Feature builder for the NCAA basketball prediction pipeline.

Four feature-group classes each expose a transform(data, pairs, season) method that
returns a DataFrame of diff features keyed on (Season, T1TeamID, T2TeamID).
The top-level build_features() function assembles enabled groups into a single matrix.

Leakage guards:
  - BoxScoreFeatures: asserts DayNum <= 132 for all regular-season rows used.
  - MasseyFeatures: asserts RankingDayNum == 133 for all Massey rows used.
  - TourneyHistoryFeatures: strict Season < S filter per matchup row.

Diff convention: all diff columns are t1_stat - t2_stat where T1TeamID is the lower ID.
"""

import re

import numpy as np
import pandas as pd

# Matches the type alias in data_loader.py
DataBundle = dict[str, pd.DataFrame]

# TeamID ranges: Men's 1000-1999, Women's 3000-3999
_WOMENS_ID_THRESHOLD = 3000


def _parse_seed(seed_str: str) -> int:
    """Extract integer seed from strings like 'W01', 'X16a', 'Z16b'."""
    m = re.search(r"\d+", str(seed_str))
    return int(m.group()) if m else 16


class SeedFeatures:
    """Parse tournament seed strings and produce t1_seed, t2_seed, seed_diff."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return seed features for every pair in the given season.

        Teams missing from the seed file in that season default to seed 16.
        Men's seeds come from data["m_seeds"]; Women's from data["w_seeds"].
        """
        m_seeds_s = data["m_seeds"][data["m_seeds"]["Season"] == season].copy()
        w_seeds_s = data["w_seeds"][data["w_seeds"]["Season"] == season].copy()

        m_seeds_s["seed_int"] = m_seeds_s["Seed"].apply(_parse_seed)
        w_seeds_s["seed_int"] = w_seeds_s["Seed"].apply(_parse_seed)

        m_seed_map: pd.Series = m_seeds_s.set_index("TeamID")["seed_int"]
        w_seed_map: pd.Series = w_seeds_s.set_index("TeamID")["seed_int"]

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        # Map Men's seeds first, then overwrite Women's rows with Women's seeds
        result["t1_seed"] = result["T1TeamID"].map(m_seed_map)
        result.loc[is_womens, "t1_seed"] = result.loc[is_womens, "T1TeamID"].map(w_seed_map)
        result["t1_seed"] = result["t1_seed"].fillna(16).astype(int)

        result["t2_seed"] = result["T2TeamID"].map(m_seed_map)
        result.loc[is_womens, "t2_seed"] = result.loc[is_womens, "T2TeamID"].map(w_seed_map)
        result["t2_seed"] = result["t2_seed"].fillna(16).astype(int)

        result["seed_diff"] = result["t1_seed"] - result["t2_seed"]

        return result[["Season", "T1TeamID", "T2TeamID", "t1_seed", "t2_seed", "seed_diff"]]


class MasseyFeatures:
    """Compute mean/std/min Massey ordinal rank features per pair (Men's data only)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return massey_consensus_diff, massey_spread_diff per pair.

        Filters to RankingDayNum == 133 (tournament selection snapshot).
        Pivots all available ranking systems to compute per-team consensus (median)
        and spread (std) across systems. If massey_top_n_systems > 0 in config,
        limits to that many systems by coverage (row count).
        Women's pairs receive zeros — Massey ordinals cover Men's only.

        Includes leakage guard asserting RankingDayNum == 133 for all rows used.
        """
        massey = data["massey"]
        massey_s = massey[(massey["Season"] == season) & (massey["RankingDayNum"] == 133)]

        # Leakage guard: every row must be from the tournament-day snapshot
        assert (massey_s["RankingDayNum"] == 133).all(), (
            "MasseyFeatures: RankingDayNum != 133 detected — data leakage!"
        )

        top_n = self.config.get("features", {}).get("massey_top_n_systems", 0)
        use_massey_individuals = self.config.get("features", {}).get("use_massey_individuals", False)
        if not massey_s.empty:
            systems_to_use = massey_s
            if top_n > 0:
                top_systems = (
                    massey_s.groupby("SystemName")["TeamID"].count()
                    .nlargest(top_n)
                    .index
                )
                systems_to_use = massey_s[massey_s["SystemName"].isin(top_systems)]

            if not systems_to_use.empty:
                pivot = systems_to_use.pivot_table(
                    index="TeamID", columns="SystemName", values="OrdinalRank", aggfunc="mean"
                )
                consensus_map: pd.Series = pivot.median(axis=1)
                spread_map: pd.Series = pivot.std(axis=1).fillna(0.0)
                if use_massey_individuals:
                    pom_map: pd.Series = (
                        pivot["POM"].fillna(consensus_map) if "POM" in pivot.columns else consensus_map
                    )
                    sag_map: pd.Series = (
                        pivot["SAG"].fillna(consensus_map) if "SAG" in pivot.columns else consensus_map
                    )
                else:
                    pom_map = pd.Series(dtype=float)
                    sag_map = pd.Series(dtype=float)
            else:
                consensus_map = pd.Series(dtype=float)
                spread_map = pd.Series(dtype=float)
                pom_map = pd.Series(dtype=float)
                sag_map = pd.Series(dtype=float)
        else:
            consensus_map = pd.Series(dtype=float)
            spread_map = pd.Series(dtype=float)
            pom_map = pd.Series(dtype=float)
            sag_map = pd.Series(dtype=float)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_consensus"] = result["T1TeamID"].map(consensus_map).fillna(0.0)
        result["t2_consensus"] = result["T2TeamID"].map(consensus_map).fillna(0.0)
        result["t1_spread"] = result["T1TeamID"].map(spread_map).fillna(0.0)
        result["t2_spread"] = result["T2TeamID"].map(spread_map).fillna(0.0)

        massey_cols = ["t1_consensus", "t2_consensus", "t1_spread", "t2_spread"]
        result.loc[is_womens, massey_cols] = 0.0

        result["massey_consensus_diff"] = result["t1_consensus"] - result["t2_consensus"]
        result["massey_spread_diff"] = result["t1_spread"] - result["t2_spread"]

        return_cols = ["Season", "T1TeamID", "T2TeamID", "massey_consensus_diff", "massey_spread_diff"]

        if use_massey_individuals:
            result["t1_pom"] = result["T1TeamID"].map(pom_map).fillna(0.0)
            result["t2_pom"] = result["T2TeamID"].map(pom_map).fillna(0.0)
            result["t1_sag"] = result["T1TeamID"].map(sag_map).fillna(0.0)
            result["t2_sag"] = result["T2TeamID"].map(sag_map).fillna(0.0)
            result.loc[is_womens, ["t1_pom", "t2_pom", "t1_sag", "t2_sag"]] = 0.0
            result["massey_pom_diff"] = result["t1_pom"] - result["t2_pom"]
            result["massey_sag_diff"] = result["t1_sag"] - result["t2_sag"]
            return_cols += ["massey_pom_diff", "massey_sag_diff"]

        return result[return_cols]


class BoxScoreFeatures:
    """Compute regular-season box-score averages and return diff features per pair."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return fg_pct_diff, assist_rate_diff, to_ratio_diff, net_pts_diff per pair.

        Uses only regular-season games with DayNum <= 132 (before tournament start).

        Includes leakage guard asserting DayNum <= 132 for both Men's and Women's rows.
        """
        m_df_s = data["m_detailed"][
            (data["m_detailed"]["Season"] == season) & (data["m_detailed"]["DayNum"] <= 132)
        ]
        assert (m_df_s["DayNum"] <= 132).all(), (
            "BoxScoreFeatures: DayNum > 132 detected — data leakage!"
        )

        w_df_s = data["w_detailed"][
            (data["w_detailed"]["Season"] == season) & (data["w_detailed"]["DayNum"] <= 132)
        ]
        assert (w_df_s["DayNum"] <= 132).all(), (
            "BoxScoreFeatures: DayNum > 132 detected — data leakage!"
        )

        def compute_team_stats(df: pd.DataFrame) -> pd.DataFrame:
            """Aggregate per-team season stats from combined winning/losing perspectives."""
            if df.empty:
                return pd.DataFrame(columns=[
                    "fg_pct", "assist_rate", "to_ratio", "net_pts",
                    "fg3_pct", "ft_pct", "def_reb", "blk", "stl", "pf",
                    "off_eff", "def_eff", "net_eff", "fta_rate",
                    "fg3a_rate", "net_pts_std",
                ])

            win_side = pd.DataFrame({
                "TeamID": df["WTeamID"].values,
                "FGM": df["WFGM"].values,
                "FGA": df["WFGA"].values,
                "Ast": df["WAst"].values,
                "TO": df["WTO"].values,
                "OR": df["WOR"].values,
                "NetPts": (df["WScore"] - df["LScore"]).values,
                "PTS": df["WScore"].values,
                "OPP_PTS": df["LScore"].values,
                "OPP_FGA": df["LFGA"].values,
                "OPP_OR": df["LOR"].values,
                "OPP_TO": df["LTO"].values,
                "OPP_FTA": df["LFTA"].values,
                "FGM3": df["WFGM3"].values,
                "FGA3": df["WFGA3"].values,
                "FTM": df["WFTM"].values,
                "FTA": df["WFTA"].values,
                "DR": df["WDR"].values,
                "Blk": df["WBlk"].values,
                "Stl": df["WStl"].values,
                "PF": df["WPF"].values,
            })
            lose_side = pd.DataFrame({
                "TeamID": df["LTeamID"].values,
                "FGM": df["LFGM"].values,
                "FGA": df["LFGA"].values,
                "Ast": df["LAst"].values,
                "TO": df["LTO"].values,
                "OR": df["LOR"].values,
                "NetPts": (df["LScore"] - df["WScore"]).values,
                "PTS": df["LScore"].values,
                "OPP_PTS": df["WScore"].values,
                "OPP_FGA": df["WFGA"].values,
                "OPP_OR": df["WOR"].values,
                "OPP_TO": df["WTO"].values,
                "OPP_FTA": df["WFTA"].values,
                "FGM3": df["LFGM3"].values,
                "FGA3": df["LFGA3"].values,
                "FTM": df["LFTM"].values,
                "FTA": df["LFTA"].values,
                "DR": df["LDR"].values,
                "Blk": df["LBlk"].values,
                "Stl": df["LStl"].values,
                "PF": df["LPF"].values,
            })
            combined = pd.concat([win_side, lose_side], ignore_index=True)

            agg = combined.groupby("TeamID").agg(
                FGM=("FGM", "sum"),
                FGA=("FGA", "sum"),
                Ast=("Ast", "sum"),
                TO=("TO", "sum"),
                OR=("OR", "sum"),
                TotalPts=("PTS", "sum"),
                TotalOppPts=("OPP_PTS", "sum"),
                OPP_FGA=("OPP_FGA", "sum"),
                OPP_OR=("OPP_OR", "sum"),
                OPP_TO=("OPP_TO", "sum"),
                OPP_FTA=("OPP_FTA", "sum"),
                TotalNetPts=("NetPts", "sum"),
                NetPts_std=("NetPts", "std"),
                Games=("NetPts", "count"),
                FGM3=("FGM3", "sum"),
                FGA3=("FGA3", "sum"),
                FTM=("FTM", "sum"),
                FTA=("FTA", "sum"),
                DR=("DR", "sum"),
                Blk=("Blk", "sum"),
                Stl=("Stl", "sum"),
                PF=("PF", "sum"),
            )

            safe_fga = agg["FGA"].replace(0, np.nan)
            agg["fg_pct"] = agg["FGM"] / safe_fga
            agg["assist_rate"] = agg["Ast"] / safe_fga
            agg["to_ratio"] = agg["TO"] / safe_fga
            agg["fta_rate"] = agg["FTA"] / safe_fga
            agg["net_pts"] = agg["TotalNetPts"] / agg["Games"].replace(0, np.nan)
            agg["net_pts_std"] = agg["NetPts_std"] / agg["Games"].replace(0, np.nan)

            safe_fga3 = agg["FGA3"].replace(0, np.nan)
            safe_fta = agg["FTA"].replace(0, np.nan)
            safe_games = agg["Games"].replace(0, np.nan)
            agg["fg3_pct"] = agg["FGM3"] / safe_fga3
            agg["fg3a_rate"] = agg["FGA3"] / safe_fga
            agg["ft_pct"] = agg["FTM"] / safe_fta
            agg["def_reb"] = agg["DR"] / safe_games
            agg["blk"] = agg["Blk"] / safe_games
            agg["stl"] = agg["Stl"] / safe_games
            agg["pf"] = agg["PF"] / safe_games

            team_poss = agg["FGA"] - agg["OR"] + agg["TO"] + 0.44 * agg["FTA"]
            opp_poss = agg["OPP_FGA"] - agg["OPP_OR"] + agg["OPP_TO"] + 0.44 * agg["OPP_FTA"]
            agg["off_eff"] = agg["TotalPts"] / team_poss.replace(0, np.nan)
            agg["def_eff"] = agg["TotalOppPts"] / opp_poss.replace(0, np.nan)
            agg["net_eff"] = agg["off_eff"] - agg["def_eff"]

            return agg[[
                "fg_pct", "assist_rate", "to_ratio", "net_pts",
                "fg3_pct", "ft_pct", "def_reb", "blk", "stl", "pf",
                "off_eff", "def_eff", "net_eff", "fta_rate",
                "fg3a_rate", "net_pts_std",
            ]].fillna(0.0)

        m_stats = compute_team_stats(m_df_s)
        w_stats = compute_team_stats(w_df_s)

        # H4a: Late-season form (DayNum 103–132, last ~4 weeks of regular season)
        m_late_df_s = data["m_detailed"][
            (data["m_detailed"]["Season"] == season)
            & (data["m_detailed"]["DayNum"] >= 103)
            & (data["m_detailed"]["DayNum"] <= 132)
        ]
        w_late_df_s = data["w_detailed"][
            (data["w_detailed"]["Season"] == season)
            & (data["w_detailed"]["DayNum"] >= 103)
            & (data["w_detailed"]["DayNum"] <= 132)
        ]
        m_late_stats = compute_team_stats(m_late_df_s)
        w_late_stats = compute_team_stats(w_late_df_s)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        for stat in [
            "fg_pct", "assist_rate", "to_ratio", "net_pts",
            "fg3_pct", "ft_pct", "def_reb", "blk", "stl", "pf",
            "off_eff", "def_eff", "net_eff", "fta_rate",
            "fg3a_rate", "net_pts_std",
        ]:
            m_col = m_stats[stat] if (not m_stats.empty and stat in m_stats.columns) else pd.Series(dtype=float)
            w_col = w_stats[stat] if (not w_stats.empty and stat in w_stats.columns) else pd.Series(dtype=float)

            result[f"t1_{stat}"] = result["T1TeamID"].map(m_col).fillna(0.0)
            result.loc[is_womens, f"t1_{stat}"] = (
                result.loc[is_womens, "T1TeamID"].map(w_col).fillna(0.0)
            )

            result[f"t2_{stat}"] = result["T2TeamID"].map(m_col).fillna(0.0)
            result.loc[is_womens, f"t2_{stat}"] = (
                result.loc[is_womens, "T2TeamID"].map(w_col).fillna(0.0)
            )

            result[f"{stat}_diff"] = result[f"t1_{stat}"] - result[f"t2_{stat}"]

        return_cols = [
            "Season", "T1TeamID", "T2TeamID",
            "fg_pct_diff", "assist_rate_diff", "to_ratio_diff", "net_pts_diff",
            "fg3_pct_diff", "ft_pct_diff", "def_reb_diff", "blk_diff", "stl_diff", "pf_diff",
            "off_eff_diff", "def_eff_diff", "net_eff_diff", "fta_rate_diff",
            "fg3a_rate_diff", "net_pts_std_diff",
        ]

        # H4c: Late-season form diff columns
        if self.config.get("features", {}).get("use_late_season_form", True):
            for stat, alias in [
                ("fg_pct", "late_fg_pct"),
                ("net_pts", "late_net_pts"),
                ("off_eff", "late_off_eff"),
                ("def_eff", "late_def_eff"),
                ("net_eff", "late_net_eff"),
            ]:
                m_col = m_late_stats[stat] if (not m_late_stats.empty and stat in m_late_stats.columns) else pd.Series(dtype=float)
                w_col = w_late_stats[stat] if (not w_late_stats.empty and stat in w_late_stats.columns) else pd.Series(dtype=float)

                result[f"t1_{alias}"] = result["T1TeamID"].map(m_col).fillna(0.0)
                result.loc[is_womens, f"t1_{alias}"] = (
                    result.loc[is_womens, "T1TeamID"].map(w_col).fillna(0.0)
                )
                result[f"t2_{alias}"] = result["T2TeamID"].map(m_col).fillna(0.0)
                result.loc[is_womens, f"t2_{alias}"] = (
                    result.loc[is_womens, "T2TeamID"].map(w_col).fillna(0.0)
                )
                result[f"{alias}_diff"] = result[f"t1_{alias}"] - result[f"t2_{alias}"]

            return_cols += ["late_fg_pct_diff", "late_net_pts_diff", "late_off_eff_diff", "late_def_eff_diff", "late_net_eff_diff"]

        if self.config.get("features", {}).get("use_momentum_slope", False):
            windows = [(73, 86), (87, 100), (101, 114), (115, 128)]

            def compute_momentum_slope(df_season: pd.DataFrame) -> pd.Series:
                """Compute momentum slope from net efficiency trend across 4 time windows."""
                if df_season.empty:
                    return pd.Series(dtype=float)

                slopes = {}
                all_teams = set(df_season["WTeamID"].tolist() + df_season["LTeamID"].tolist())

                for team_id in all_teams:
                    eff_by_window = []
                    valid = True
                    for (d_lo, d_hi) in windows:
                        window_df = df_season[
                            (df_season["DayNum"] >= d_lo) & (df_season["DayNum"] <= d_hi)
                        ]
                        # Team's games in this window
                        w_games = window_df[window_df["WTeamID"] == team_id]
                        l_games = window_df[window_df["LTeamID"] == team_id]
                        n_games = len(w_games) + len(l_games)
                        if n_games < 3:
                            valid = False
                            break
                        # Net efficiency = (PTS scored - PTS allowed) / possessions approximation
                        pts_w = w_games["WScore"].sum()
                        opp_w = w_games["LScore"].sum()
                        pts_l = l_games["LScore"].sum()
                        opp_l = l_games["WScore"].sum()
                        total_pts = pts_w + pts_l
                        total_opp = opp_w + opp_l
                        net_margin = (total_pts - total_opp) / n_games
                        eff_by_window.append(net_margin)

                    if valid and len(eff_by_window) == 4:
                        slope = float(np.polyfit([0, 1, 2, 3], eff_by_window, deg=1)[0])
                        slopes[team_id] = slope

                return pd.Series(slopes)

            m_slopes = compute_momentum_slope(m_df_s)
            w_slopes = compute_momentum_slope(w_df_s)

            result["t1_momentum_slope"] = result["T1TeamID"].map(m_slopes).fillna(0.0)
            result.loc[is_womens, "t1_momentum_slope"] = (
                result.loc[is_womens, "T1TeamID"].map(w_slopes).fillna(0.0)
            )
            result["t2_momentum_slope"] = result["T2TeamID"].map(m_slopes).fillna(0.0)
            result.loc[is_womens, "t2_momentum_slope"] = (
                result.loc[is_womens, "T2TeamID"].map(w_slopes).fillna(0.0)
            )
            result["momentum_slope_diff"] = result["t1_momentum_slope"] - result["t2_momentum_slope"]
            return_cols.append("momentum_slope_diff")

        return result[return_cols]


class TourneyHistoryFeatures:
    """Compute rolling tournament history features over a configurable lookback window."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return 6 diff features derived from prior-season tournament records.

        Uses strict Season < S filter — the current season's tournament is never included.
        Window: seasons in [season - window, season - 1] (inclusive on both ends).

        Features per team before differencing:
          appearances     — distinct seasons with at least one game in the window
          wins            — total tournament wins across the window
          win_rate        — wins / games_played (0.0 if no history)
          best_round      — max single-season win count (proxy for deepest round reached)
          final_four_count — seasons where the team won >= 5 games (championship game or better)
          champion_count  — seasons where the team won exactly 6 games (national champion)
        """
        window: int = self.config.get("tourney_history_window", 5)

        def compute_history(tourney_df: pd.DataFrame) -> pd.DataFrame:
            """Build per-team history stats from a compact tourney results frame."""
            _history_cols = [
                "appearances", "wins", "win_rate",
                "best_round", "final_four_count",
            ]
            mask = (tourney_df["Season"] >= season - window) & (tourney_df["Season"] < season)
            filtered = tourney_df[mask]

            if filtered.empty:
                return pd.DataFrame(columns=_history_cols)

            # Wins per team per season (only WTeamID earns a win)
            season_wins = (
                filtered.groupby(["Season", "WTeamID"])
                .size()
                .reset_index(name="season_wins")
                .rename(columns={"WTeamID": "TeamID"})
            )

            # All games: every team that appears as W or L
            w_rows = filtered[["Season", "WTeamID"]].rename(columns={"WTeamID": "TeamID"})
            l_rows = filtered[["Season", "LTeamID"]].rename(columns={"LTeamID": "TeamID"})
            all_games = pd.concat([w_rows, l_rows], ignore_index=True)

            appearances = all_games.groupby("TeamID")["Season"].nunique().rename("appearances")
            total_games = all_games.groupby("TeamID").size().rename("games_played")
            total_wins = season_wins.groupby("TeamID")["season_wins"].sum().rename("wins")
            best_round = season_wins.groupby("TeamID")["season_wins"].max().rename("best_round")

            # final_four_count: seasons where team won >= 5 games (finalist or champion)
            ff_count = (
                season_wins[season_wins["season_wins"] >= 5]
                .groupby("TeamID")
                .size()
                .rename("final_four_count")
            )

            stats = pd.concat(
                [appearances, total_wins, total_games, best_round, ff_count],
                axis=1,
            ).fillna(0.0)

            # win_rate computed after concat so games_played denominator is available
            stats["win_rate"] = (
                stats["wins"] / stats["games_played"].replace(0.0, np.nan)
            ).fillna(0.0)

            return stats[_history_cols]

        m_hist = compute_history(data["m_tourney_compact"])
        w_hist = compute_history(data["w_tourney_compact"])

        hist_cols = [
            "appearances", "wins", "win_rate",
            "best_round", "final_four_count",
        ]

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        for col in hist_cols:
            m_col = (
                m_hist[col]
                if (not m_hist.empty and col in m_hist.columns)
                else pd.Series(dtype=float)
            )
            w_col = (
                w_hist[col]
                if (not w_hist.empty and col in w_hist.columns)
                else pd.Series(dtype=float)
            )

            result[f"t1_{col}"] = result["T1TeamID"].map(m_col).fillna(0.0)
            result.loc[is_womens, f"t1_{col}"] = (
                result.loc[is_womens, "T1TeamID"].map(w_col).fillna(0.0)
            )

            result[f"t2_{col}"] = result["T2TeamID"].map(m_col).fillna(0.0)
            result.loc[is_womens, f"t2_{col}"] = (
                result.loc[is_womens, "T2TeamID"].map(w_col).fillna(0.0)
            )

            result[f"tourney_{col}_diff"] = result[f"t1_{col}"] - result[f"t2_{col}"]

        diff_cols = ["Season", "T1TeamID", "T2TeamID"] + [
            f"tourney_{col}_diff" for col in hist_cols
            if col != "final_four_count"
        ]
        return result[diff_cols]


class CoachHistoryFeatures:
    """Compute career tournament history features for each team's current head coach (Men's only)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return 3 diff features based on the current head coach's career tourney record.

        For Men's teams, identifies the head coach for the given season (using
        FirstDayNum <= 133 <= LastDayNum), then aggregates that coach's career
        tournament record across ALL programs from seasons strictly < `season`.

        Features per team before differencing:
          coach_tourney_appearances  — distinct seasons where coach's team had >= 1 tourney game
          coach_win_rate             — career tourney wins / career tourney games (0.0 if no history)
          coach_ff_count             — seasons where coach's team won >= 5 tourney games

        Women's pairs receive zeros — coach data not available for Women's.
        Includes leakage guard: only Season < current season is used.
        """
        coaches = data["m_coaches"]

        # Current season head coaches: coach active on tourney selection day (DayNum 133)
        current_coaches = coaches[
            (coaches["Season"] == season)
            & (coaches["FirstDayNum"] <= 133)
            & (coaches["LastDayNum"] >= 133)
        ]
        team_to_coach: dict = (
            current_coaches.groupby("TeamID")["CoachName"].first().to_dict()
        )

        # Leakage guard: only historical seasons (strict Season < season)
        tourney = data["m_tourney_compact"]
        hist_tourney = tourney[tourney["Season"] < season]

        # Coach lookup for historical seasons: coach active at tourney selection day
        hist_coaches = coaches[
            (coaches["Season"] < season)
            & (coaches["FirstDayNum"] <= 133)
            & (coaches["LastDayNum"] >= 133)
        ]
        coach_lookup = hist_coaches.groupby(["Season", "TeamID"])["CoachName"].first()

        if not hist_tourney.empty and not hist_coaches.empty:
            # Build flat rows: (Season, TeamID, is_win) for W and L sides
            w_games = hist_tourney[["Season", "WTeamID"]].copy().rename(columns={"WTeamID": "TeamID"})
            w_games["is_win"] = 1
            l_games = hist_tourney[["Season", "LTeamID"]].copy().rename(columns={"LTeamID": "TeamID"})
            l_games["is_win"] = 0

            all_coach_games = pd.concat([w_games, l_games], ignore_index=True)
            all_coach_games = all_coach_games.join(coach_lookup.rename("CoachName"), on=["Season", "TeamID"])
            all_coach_games = all_coach_games.dropna(subset=["CoachName"])

            # Season win counts per coach (for ff_count)
            season_wins = (
                all_coach_games[all_coach_games["is_win"] == 1]
                .groupby(["Season", "CoachName"])
                .size()
                .reset_index(name="season_win_count")
            )

            # Career aggregates per coach
            agg = all_coach_games.groupby("CoachName").agg(
                career_appearances=("Season", "nunique"),
                total_wins=("is_win", "sum"),
                total_games=("is_win", "count"),
            )
            agg["career_win_rate"] = (
                agg["total_wins"] / agg["total_games"].replace(0, np.nan)
            ).fillna(0.0)

            # ff_count: seasons where coach's team won >= 5 tourney games
            ff_count = (
                season_wins[season_wins["season_win_count"] >= 5]
                .groupby("CoachName")
                .size()
                .rename("career_ff_count")
            )
            agg = agg.join(ff_count).fillna(0.0)

            career_appearances = agg["career_appearances"]
            career_win_rate = agg["career_win_rate"]
            career_ff_count = agg["career_ff_count"]
        else:
            career_appearances = pd.Series(dtype=float)
            career_win_rate = pd.Series(dtype=float)
            career_ff_count = pd.Series(dtype=float)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        for team_col, prefix in [("T1TeamID", "t1"), ("T2TeamID", "t2")]:
            coach_series = result[team_col].map(team_to_coach)
            result[f"{prefix}_coach_appearances"] = coach_series.map(career_appearances).fillna(0.0)
            result[f"{prefix}_coach_win_rate"] = coach_series.map(career_win_rate).fillna(0.0)
            result[f"{prefix}_coach_ff_count"] = coach_series.map(career_ff_count).fillna(0.0)

        # Force zeros for Women's pairs — coach data not available for Women's
        womens_cols = [
            "t1_coach_appearances", "t2_coach_appearances",
            "t1_coach_win_rate", "t2_coach_win_rate",
            "t1_coach_ff_count", "t2_coach_ff_count",
        ]
        result.loc[is_womens, womens_cols] = 0.0

        result["coach_tourney_appearances_diff"] = (
            result["t1_coach_appearances"] - result["t2_coach_appearances"]
        )
        result["coach_win_rate_diff"] = (
            result["t1_coach_win_rate"] - result["t2_coach_win_rate"]
        )
        result["coach_ff_count_diff"] = (
            result["t1_coach_ff_count"] - result["t2_coach_ff_count"]
        )

        return result[[
            "Season", "T1TeamID", "T2TeamID",
            "coach_win_rate_diff",
        ]]


class SeasonWinRateFeatures:
    """Compute regular-season win rate, wins, and strength of schedule per pair."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return win_rate_diff, wins_diff, sos_diff per pair.

        Win rate and wins computed from regular-season games (DayNum <= 132).
        SoS for Men's: average Massey mean rank (RankingDayNum == 133) of opponents.
        SoS for Women's: average opponent regular-season win rate (no Massey coverage).

        Leakage guard: asserts DayNum <= 132 for all regular-season rows used.
        """

        def compute_win_stats(compact_df: pd.DataFrame) -> pd.DataFrame:
            if compact_df.empty:
                return pd.DataFrame(columns=["win_rate", "wins"])
            w_rows = compact_df[["WTeamID"]].rename(columns={"WTeamID": "TeamID"})
            w_rows = w_rows.copy()
            w_rows["is_win"] = 1
            l_rows = compact_df[["LTeamID"]].rename(columns={"LTeamID": "TeamID"})
            l_rows = l_rows.copy()
            l_rows["is_win"] = 0
            all_games = pd.concat([w_rows, l_rows], ignore_index=True)
            agg = all_games.groupby("TeamID").agg(
                wins=("is_win", "sum"),
                games=("is_win", "count"),
            )
            agg["win_rate"] = agg["wins"] / agg["games"].replace(0, np.nan)
            return agg[["win_rate", "wins"]].fillna(0.0)

        m_compact = data["m_compact"]
        m_s = m_compact[(m_compact["Season"] == season) & (m_compact["DayNum"] <= 132)]
        assert (m_s["DayNum"] <= 132).all(), (
            "SeasonWinRateFeatures: DayNum > 132 detected — data leakage!"
        )

        w_compact = data["w_compact"]
        w_s = w_compact[(w_compact["Season"] == season) & (w_compact["DayNum"] <= 132)]
        assert (w_s["DayNum"] <= 132).all(), (
            "SeasonWinRateFeatures: DayNum > 132 detected — data leakage!"
        )

        m_stats = compute_win_stats(m_s)
        w_stats = compute_win_stats(w_s)

        m_win_rate: pd.Series = m_stats["win_rate"] if not m_stats.empty else pd.Series(dtype=float)
        m_wins: pd.Series = m_stats["wins"] if not m_stats.empty else pd.Series(dtype=float)
        w_win_rate: pd.Series = w_stats["win_rate"] if not w_stats.empty else pd.Series(dtype=float)
        w_wins: pd.Series = w_stats["wins"] if not w_stats.empty else pd.Series(dtype=float)

        # Men's SoS: average Massey mean rank of regular-season opponents at RankingDayNum == 133
        massey = data["massey"]
        massey_s = massey[(massey["Season"] == season) & (massey["RankingDayNum"] == 133)]
        massey_mean_rank = massey_s.groupby("TeamID")["OrdinalRank"].mean()

        if not m_s.empty:
            m_w = m_s[["WTeamID", "LTeamID"]].rename(columns={"WTeamID": "TeamID", "LTeamID": "OppID"})
            m_l = m_s[["LTeamID", "WTeamID"]].rename(columns={"LTeamID": "TeamID", "WTeamID": "OppID"})
            m_schedule = pd.concat([m_w, m_l], ignore_index=True)
            m_schedule["opp_rank"] = m_schedule["OppID"].map(massey_mean_rank)
            sos_m: pd.Series = m_schedule.groupby("TeamID")["opp_rank"].mean()
        else:
            sos_m = pd.Series(dtype=float)

        # Women's SoS: average opponent regular-season win rate
        if not w_s.empty:
            w_w = w_s[["WTeamID", "LTeamID"]].rename(columns={"WTeamID": "TeamID", "LTeamID": "OppID"})
            w_l = w_s[["LTeamID", "WTeamID"]].rename(columns={"LTeamID": "TeamID", "WTeamID": "OppID"})
            w_schedule = pd.concat([w_w, w_l], ignore_index=True)
            w_schedule["opp_win_rate"] = w_schedule["OppID"].map(w_win_rate)
            sos_w: pd.Series = w_schedule.groupby("TeamID")["opp_win_rate"].mean()
        else:
            sos_w = pd.Series(dtype=float)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_win_rate"] = result["T1TeamID"].map(m_win_rate).fillna(0.0)
        result.loc[is_womens, "t1_win_rate"] = result.loc[is_womens, "T1TeamID"].map(w_win_rate).fillna(0.0)
        result["t2_win_rate"] = result["T2TeamID"].map(m_win_rate).fillna(0.0)
        result.loc[is_womens, "t2_win_rate"] = result.loc[is_womens, "T2TeamID"].map(w_win_rate).fillna(0.0)
        result["win_rate_diff"] = result["t1_win_rate"] - result["t2_win_rate"]

        result["t1_wins"] = result["T1TeamID"].map(m_wins).fillna(0.0)
        result.loc[is_womens, "t1_wins"] = result.loc[is_womens, "T1TeamID"].map(w_wins).fillna(0.0)
        result["t2_wins"] = result["T2TeamID"].map(m_wins).fillna(0.0)
        result.loc[is_womens, "t2_wins"] = result.loc[is_womens, "T2TeamID"].map(w_wins).fillna(0.0)
        result["wins_diff"] = result["t1_wins"] - result["t2_wins"]

        # SoS: Men's use Massey opponent rank, Women's use opponent win rate
        result["t1_sos"] = result["T1TeamID"].map(sos_m).fillna(0.0)
        result.loc[is_womens, "t1_sos"] = result.loc[is_womens, "T1TeamID"].map(sos_w).fillna(0.0)
        result["t2_sos"] = result["T2TeamID"].map(sos_m).fillna(0.0)
        result.loc[is_womens, "t2_sos"] = result.loc[is_womens, "T2TeamID"].map(sos_w).fillna(0.0)
        result["sos_diff"] = result["t1_sos"] - result["t2_sos"]

        return result[["Season", "T1TeamID", "T2TeamID", "win_rate_diff", "wins_diff", "sos_diff"]]


class QualityWinRateFeatures:
    """Compute win rate against tournament-quality opponents (seeded teams from prior season)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return quality_win_rate_diff per pair.

        'Quality opponent' = a team that was seeded in the PRIOR season's NCAA tournament.
        This avoids leakage (we cannot know the current season's tournament participants at
        feature-build time). Uses DayNum <= 132.
        """
        prior_season = season - 1

        # Get seeded teams from the PRIOR season to use as "quality opponent" proxies
        m_prior_seeds = data["m_seeds"][data["m_seeds"]["Season"] == prior_season]["TeamID"].unique()
        w_prior_seeds = data["w_seeds"][data["w_seeds"]["Season"] == prior_season]["TeamID"].unique()
        m_quality_set = set(m_prior_seeds)
        w_quality_set = set(w_prior_seeds)

        def compute_quality_win_rate(compact_df: pd.DataFrame, quality_set: set) -> pd.Series:
            """Returns per-team win rate vs quality opponents (teams in quality_set)."""
            if compact_df.empty or not quality_set:
                return pd.Series(dtype=float)

            # Filter to games where at least one team is a quality opponent
            vs_quality = compact_df[
                compact_df["WTeamID"].isin(quality_set) | compact_df["LTeamID"].isin(quality_set)
            ].copy()

            if vs_quality.empty:
                return pd.Series(dtype=float)

            # Win team view: WTeamID won against LTeamID (quality opponent check: LTeamID in quality_set)
            w_vs_quality = vs_quality[vs_quality["LTeamID"].isin(quality_set)][["WTeamID"]].copy()
            w_vs_quality["is_win"] = 1
            w_vs_quality = w_vs_quality.rename(columns={"WTeamID": "TeamID"})

            l_vs_quality = vs_quality[vs_quality["WTeamID"].isin(quality_set)][["LTeamID"]].copy()
            l_vs_quality["is_win"] = 0
            l_vs_quality = l_vs_quality.rename(columns={"LTeamID": "TeamID"})

            all_vs_quality = pd.concat([w_vs_quality, l_vs_quality], ignore_index=True)
            if all_vs_quality.empty:
                return pd.Series(dtype=float)

            agg = all_vs_quality.groupby("TeamID").agg(
                wins=("is_win", "sum"),
                games=("is_win", "count"),
            )
            quality_win_rate = (agg["wins"] / agg["games"].replace(0, np.nan)).fillna(0.0)
            return quality_win_rate

        m_compact_s = data["m_compact"][
            (data["m_compact"]["Season"] == season) & (data["m_compact"]["DayNum"] <= 132)
        ]
        w_compact_s = data["w_compact"][
            (data["w_compact"]["Season"] == season) & (data["w_compact"]["DayNum"] <= 132)
        ]

        m_qwr = compute_quality_win_rate(m_compact_s, m_quality_set)
        w_qwr = compute_quality_win_rate(w_compact_s, w_quality_set)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_qwr"] = result["T1TeamID"].map(m_qwr).fillna(0.0)
        result.loc[is_womens, "t1_qwr"] = result.loc[is_womens, "T1TeamID"].map(w_qwr).fillna(0.0)
        result["t2_qwr"] = result["T2TeamID"].map(m_qwr).fillna(0.0)
        result.loc[is_womens, "t2_qwr"] = result.loc[is_womens, "T2TeamID"].map(w_qwr).fillna(0.0)
        result["quality_win_rate_diff"] = result["t1_qwr"] - result["t2_qwr"]

        return result[["Season", "T1TeamID", "T2TeamID", "quality_win_rate_diff"]]


class ConferenceTourneyFeatures:
    """Compute conference tournament wins and championship indicators per pair (Men's only)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return conf_tourney_wins_diff and conf_champion_diff per pair.

        Filters to Season == season and DayNum <= 132.
        Leakage guard: asserts DayNum <= 132 for all rows used.
        Women's pairs receive zeros — only Men's conference tourney data is used.
        """
        conf_tourney = data["m_conf_tourney"]
        filtered = conf_tourney[
            (conf_tourney["Season"] == season) & (conf_tourney["DayNum"] <= 132)
        ].copy()

        # Leakage guard: confirmed max DayNum in MConferenceTourneyGames.csv is 132
        assert (filtered["DayNum"] <= 132).all(), (
            "ConferenceTourneyFeatures: DayNum > 132 detected — data leakage!"
        )

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        if not filtered.empty:
            # Total conference tournament wins per team
            conf_wins: pd.Series = (
                filtered.groupby("WTeamID").size().rename("conf_tourney_wins")
            )

            # Conference champion: winner of the last game (max DayNum) per conference
            max_day_by_conf = (
                filtered.groupby("ConfAbbrev")["DayNum"].max().reset_index()
                .rename(columns={"DayNum": "MaxDayNum"})
            )
            final_games = filtered.merge(max_day_by_conf, on="ConfAbbrev")
            final_games = final_games[final_games["DayNum"] == final_games["MaxDayNum"]]
            conf_champ: pd.Series = (
                final_games.groupby("WTeamID").size().rename("conf_champion").clip(upper=1)
            )
        else:
            conf_wins = pd.Series(dtype=float)
            conf_champ = pd.Series(dtype=float)

        for team_col, prefix in [("T1TeamID", "t1"), ("T2TeamID", "t2")]:
            result[f"{prefix}_conf_wins"] = result[team_col].map(conf_wins).fillna(0.0)
            result[f"{prefix}_conf_champion"] = result[team_col].map(conf_champ).fillna(0.0)

        # Zero-fill Women's rows — no Women's conference tourney data used
        result.loc[is_womens, ["t1_conf_wins", "t2_conf_wins", "t1_conf_champion", "t2_conf_champion"]] = 0.0

        result["conf_tourney_wins_diff"] = result["t1_conf_wins"] - result["t2_conf_wins"]

        return result[["Season", "T1TeamID", "T2TeamID", "conf_tourney_wins_diff"]]


class EloFeatures:
    """Compute season-end Elo ratings per team, producing t1_elo_diff and t1_elo_winrate_diff."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return Elo diff features for every pair in the given season.

        Elo resets to 1500 at the start of each season. Games are processed in DayNum order
        (DayNum <= 132 only). K_eff = K_base * ln(min(margin, 20) + 1).
        Men's uses m_compact; Women's uses w_compact. Missing teams default to 1500 (0 diff).
        """
        k_base = self.config.get("features", {}).get("elo_k_base", 20)

        def compute_elo(compact_df: pd.DataFrame) -> dict:
            season_games = compact_df[
                (compact_df["Season"] == season) & (compact_df["DayNum"] <= 132)
            ].sort_values("DayNum")
            elo: dict = {}
            for row in season_games.itertuples(index=False):
                w_id, l_id = row.WTeamID, row.LTeamID
                margin = abs(row.WScore - row.LScore)
                w_elo = elo.get(w_id, 1500.0)
                l_elo = elo.get(l_id, 1500.0)
                e_w = 1.0 / (1.0 + 10.0 ** ((l_elo - w_elo) / 400.0))
                k_eff = k_base * np.log(min(margin, 20) + 1)
                elo[w_id] = w_elo + k_eff * (1.0 - e_w)
                elo[l_id] = l_elo - k_eff * (1.0 - e_w)
            return elo

        m_elo = compute_elo(data["m_compact"])
        w_elo = compute_elo(data["w_compact"])

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_elo"] = result["T1TeamID"].map(m_elo).fillna(1500.0)
        result.loc[is_womens, "t1_elo"] = (
            result.loc[is_womens, "T1TeamID"].map(w_elo).fillna(1500.0)
        )
        result["t2_elo"] = result["T2TeamID"].map(m_elo).fillna(1500.0)
        result.loc[is_womens, "t2_elo"] = (
            result.loc[is_womens, "T2TeamID"].map(w_elo).fillna(1500.0)
        )

        result["t1_elo_diff"] = result["t1_elo"] - result["t2_elo"]
        result["t1_elo_winrate_diff"] = 1.0 / (1.0 + 10.0 ** (-result["t1_elo_diff"] / 400.0))

        return result[["Season", "T1TeamID", "T2TeamID", "t1_elo_diff", "t1_elo_winrate_diff"]]


class PythagoreanFeatures:
    """Compute Pythagorean win expectation per team, producing pyth_exp_diff."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return pyth_exp_diff for every pair in the given season.

        Pythagorean expectation: PF^11.5 / (PF^11.5 + PA^11.5).
        Computed from regular-season games with DayNum <= 132.
        Men's uses m_compact; Women's uses w_compact.
        """
        exponent = 11.5

        def compute_pyth(compact_df: pd.DataFrame) -> pd.Series:
            season_games = compact_df[
                (compact_df["Season"] == season) & (compact_df["DayNum"] <= 132)
            ]
            if season_games.empty:
                return pd.Series(dtype=float)
            w_pf = season_games.groupby("WTeamID")["WScore"].sum()
            w_pa = season_games.groupby("WTeamID")["LScore"].sum()
            l_pf = season_games.groupby("LTeamID")["LScore"].sum()
            l_pa = season_games.groupby("LTeamID")["WScore"].sum()
            pf = w_pf.add(l_pf, fill_value=0.0)
            pa = w_pa.add(l_pa, fill_value=0.0)
            all_teams = pf.index.union(pa.index)
            pf = pf.reindex(all_teams, fill_value=0.0)
            pa = pa.reindex(all_teams, fill_value=0.0)
            pf_exp = pf ** exponent
            pa_exp = pa ** exponent
            denom = (pf_exp + pa_exp).replace(0, np.nan)
            return (pf_exp / denom).fillna(0.5)

        m_pyth = compute_pyth(data["m_compact"])
        w_pyth = compute_pyth(data["w_compact"])

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_pyth"] = result["T1TeamID"].map(m_pyth).fillna(0.5)
        result.loc[is_womens, "t1_pyth"] = (
            result.loc[is_womens, "T1TeamID"].map(w_pyth).fillna(0.5)
        )
        result["t2_pyth"] = result["T2TeamID"].map(m_pyth).fillna(0.5)
        result.loc[is_womens, "t2_pyth"] = (
            result.loc[is_womens, "T2TeamID"].map(w_pyth).fillna(0.5)
        )
        result["pyth_exp_diff"] = result["t1_pyth"] - result["t2_pyth"]

        return result[["Season", "T1TeamID", "T2TeamID", "pyth_exp_diff"]]


class SeedMatchupFeatures:
    """Compute historical seed-pair win rate from prior tournament results."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def transform(self, data: DataBundle, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
        """Return seed_matchup_hist_rate for every pair.

        Builds {(s1, s2): [lower_seed_wins, total]} from seasons < S (leakage guard).
        Canonical: s1 <= s2 (lower seed number = better team).
        win_rate = P(better-seeded team wins).
        Women's pairs prefer Women's table; fall back to Men's when count < threshold.
        Default fill: 0.5 for unseen seed pairs.
        """
        fallback_threshold = self.config.get("features", {}).get(
            "seed_matchup_fallback_threshold", 3
        )

        def build_counts(tourney_df: pd.DataFrame, seeds_df: pd.DataFrame) -> dict:
            hist = tourney_df[tourney_df["Season"] < season][["Season", "WTeamID", "LTeamID"]].copy()
            if hist.empty:
                return {}
            seeds = seeds_df[seeds_df["Season"] < season][["Season", "TeamID", "Seed"]].copy()
            seeds["seed_int"] = seeds["Seed"].apply(_parse_seed)
            hist = hist.merge(
                seeds[["Season", "TeamID", "seed_int"]].rename(
                    columns={"TeamID": "WTeamID", "seed_int": "w_seed"}
                ),
                on=["Season", "WTeamID"],
                how="left",
            )
            hist = hist.merge(
                seeds[["Season", "TeamID", "seed_int"]].rename(
                    columns={"TeamID": "LTeamID", "seed_int": "l_seed"}
                ),
                on=["Season", "LTeamID"],
                how="left",
            )
            hist = hist.dropna(subset=["w_seed", "l_seed"])
            hist["w_seed"] = hist["w_seed"].astype(int)
            hist["l_seed"] = hist["l_seed"].astype(int)
            hist["s1"] = hist[["w_seed", "l_seed"]].min(axis=1)
            hist["s2"] = hist[["w_seed", "l_seed"]].max(axis=1)
            hist["lower_won"] = (hist["w_seed"] <= hist["l_seed"]).astype(int)
            grp = hist.groupby(["s1", "s2"]).agg(
                wins=("lower_won", "sum"),
                total=("lower_won", "count"),
            )
            return {
                (int(idx[0]), int(idx[1])): [int(r["wins"]), int(r["total"])]
                for idx, r in grp.iterrows()
            }

        m_counts = build_counts(data["m_tourney_compact"], data["m_seeds"])
        w_counts = build_counts(data["w_tourney_compact"], data["w_seeds"])

        def to_rate(counts: dict) -> dict:
            return {k: v[0] / v[1] if v[1] > 0 else 0.5 for k, v in counts.items()}

        m_rates = to_rate(m_counts)
        w_rates = to_rate(w_counts)

        m_seeds_s = data["m_seeds"][data["m_seeds"]["Season"] == season].copy()
        w_seeds_s = data["w_seeds"][data["w_seeds"]["Season"] == season].copy()
        m_seeds_s["seed_int"] = m_seeds_s["Seed"].apply(_parse_seed)
        w_seeds_s["seed_int"] = w_seeds_s["Seed"].apply(_parse_seed)
        m_seed_map: dict = m_seeds_s.set_index("TeamID")["seed_int"].to_dict()
        w_seed_map: dict = w_seeds_s.set_index("TeamID")["seed_int"].to_dict()

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        result["t1_s"] = result["T1TeamID"].map(m_seed_map).fillna(16).astype(int)
        result.loc[is_womens, "t1_s"] = (
            result.loc[is_womens, "T1TeamID"].map(w_seed_map).fillna(16).astype(int)
        )
        result["t2_s"] = result["T2TeamID"].map(m_seed_map).fillna(16).astype(int)
        result.loc[is_womens, "t2_s"] = (
            result.loc[is_womens, "T2TeamID"].map(w_seed_map).fillna(16).astype(int)
        )
        result["s1"] = result[["t1_s", "t2_s"]].min(axis=1)
        result["s2"] = result[["t1_s", "t2_s"]].max(axis=1)
        result["t1_is_lower"] = result["t1_s"] <= result["t2_s"]

        def lookup_rate(row) -> float:
            key = (int(row.s1), int(row.s2))
            is_w = row.T1TeamID >= _WOMENS_ID_THRESHOLD
            if is_w:
                total = w_counts.get(key, [0, 0])[1]
                rate = (
                    w_rates.get(key, 0.5)
                    if total >= fallback_threshold
                    else m_rates.get(key, 0.5)
                )
            else:
                rate = m_rates.get(key, 0.5)
            return rate if row.t1_is_lower else (1.0 - rate)

        result["seed_matchup_hist_rate"] = [
            lookup_rate(r) for r in result.itertuples(index=False)
        ]

        return result[["Season", "T1TeamID", "T2TeamID", "seed_matchup_hist_rate"]]


def build_features(
    data: DataBundle,
    pairs: pd.DataFrame,
    config: dict,
    label_col: str | None = "label",
) -> pd.DataFrame:
    """Assemble enabled feature groups into a single feature DataFrame.

    Iterates over each unique Season in pairs, calls each enabled feature
    class's transform(), and left-merges results onto the base pair rows.

    Feature flags (from config["features"]):
      use_massey        — include MasseyFeatures (default True)
      use_box_score     — include BoxScoreFeatures (default True)
      use_tourney_history — include TourneyHistoryFeatures (default True)

    SeedFeatures is always enabled.

    A binary `gender` column is always added: 0 = Men's, 1 = Women's.

    Args:
        data: DataBundle returned by load_data().
        pairs: DataFrame with Season, T1TeamID, T2TeamID columns; label optional.
        config: Pipeline config dict containing feature flags and window settings.
        label_col: Name of the label column to preserve if present.

    Returns:
        Feature DataFrame with all enabled feature columns plus label when present.
        Remaining NaN values (teams without data) are filled with 0.
    """
    feature_flags: dict = config.get("features", {})
    has_label = label_col in pairs.columns

    seasons = sorted(pairs["Season"].unique())
    all_season_frames: list[pd.DataFrame] = []

    for season in seasons:
        season_pairs = pairs[pairs["Season"] == season].copy()

        # Base frame: key columns + label if present
        keep_cols = ["Season", "T1TeamID", "T2TeamID"]
        if has_label:
            assert label_col is not None
            keep_cols.append(label_col)
        base = season_pairs[keep_cols].copy()

        # Gender feature derived from TeamID range
        base["gender"] = (base["T1TeamID"] >= _WOMENS_ID_THRESHOLD).astype(int)

        feature_dfs: list[pd.DataFrame] = []

        # SeedFeatures — always enabled
        feature_dfs.append(SeedFeatures(config).transform(data, season_pairs, season))

        if feature_flags.get("use_massey", True):
            feature_dfs.append(MasseyFeatures(config).transform(data, season_pairs, season))

        if feature_flags.get("use_box_score", True):
            feature_dfs.append(BoxScoreFeatures(config).transform(data, season_pairs, season))

        if feature_flags.get("use_tourney_history", True):
            feature_dfs.append(
                TourneyHistoryFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_coach_history", True):
            feature_dfs.append(
                CoachHistoryFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_win_rate", True):
            feature_dfs.append(
                SeasonWinRateFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_quality_win_rate", False):
            feature_dfs.append(
                QualityWinRateFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_conf_tourney", False):
            feature_dfs.append(
                ConferenceTourneyFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_elo", False):
            feature_dfs.append(
                EloFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_pythagorean", False):
            feature_dfs.append(
                PythagoreanFeatures(config).transform(data, season_pairs, season)
            )

        if feature_flags.get("use_seed_matchup", False):
            feature_dfs.append(
                SeedMatchupFeatures(config).transform(data, season_pairs, season)
            )

        # Merge each feature group onto the base frame
        merged = base
        for feat_df in feature_dfs:
            feat_only_cols = [
                c for c in feat_df.columns
                if c not in ("Season", "T1TeamID", "T2TeamID")
            ]
            merged = merged.merge(
                feat_df[["Season", "T1TeamID", "T2TeamID"] + feat_only_cols],
                on=["Season", "T1TeamID", "T2TeamID"],
                how="left",
            )

        all_season_frames.append(merged)

    result = pd.concat(all_season_frames, ignore_index=True)

    # Fill any residual NaNs in numeric columns with 0
    numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
    result[numeric_cols] = result[numeric_cols].fillna(0.0)

    return result
