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
        """Return massey_mean_diff, massey_std_diff, massey_min_diff per pair.

        Filters to RankingDayNum == 133 (tournament selection snapshot).
        Women's pairs receive zeros — Massey ordinals cover Men's only.

        Includes leakage guard asserting RankingDayNum == 133 for all rows used.
        """
        massey = data["massey"]
        massey_s = massey[(massey["Season"] == season) & (massey["RankingDayNum"] == 133)]

        # Leakage guard: every row must be from the tournament-day snapshot
        assert (massey_s["RankingDayNum"] == 133).all(), (
            "MasseyFeatures: RankingDayNum != 133 detected — data leakage!"
        )

        if not massey_s.empty:
            team_stats = massey_s.groupby("TeamID")["OrdinalRank"].agg(
                mean_rank="mean",
                std_rank="std",
                min_rank="min",
            )
            # std_rank is NaN for teams with only one ranking system
            team_stats["std_rank"] = team_stats["std_rank"].fillna(0.0)
            mean_map: pd.Series = team_stats["mean_rank"]
            std_map: pd.Series = team_stats["std_rank"]
            min_map: pd.Series = team_stats["min_rank"]

            # H2a: Pivot top-3 individual systems to wide format (one column per system)
            sys_s = massey_s[massey_s["SystemName"].isin(["POM", "SAG", "MAS"])]
            if not sys_s.empty:
                sys_pivot = sys_s.pivot_table(
                    index="TeamID", columns="SystemName", values="OrdinalRank", aggfunc="mean"
                )
                sys_pivot.columns = [c.lower() + "_rank" for c in sys_pivot.columns]
                pom_map: pd.Series = sys_pivot["pom_rank"] if "pom_rank" in sys_pivot.columns else pd.Series(dtype=float)
                sag_map: pd.Series = sys_pivot["sag_rank"] if "sag_rank" in sys_pivot.columns else pd.Series(dtype=float)
                mas_map: pd.Series = sys_pivot["mas_rank"] if "mas_rank" in sys_pivot.columns else pd.Series(dtype=float)
            else:
                pom_map = sag_map = mas_map = pd.Series(dtype=float)
        else:
            mean_map = std_map = min_map = pd.Series(dtype=float)
            pom_map = sag_map = mas_map = pd.Series(dtype=float)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()

        result["t1_massey_mean"] = result["T1TeamID"].map(mean_map).fillna(0.0)
        result["t2_massey_mean"] = result["T2TeamID"].map(mean_map).fillna(0.0)
        result["t1_massey_std"] = result["T1TeamID"].map(std_map).fillna(0.0)
        result["t2_massey_std"] = result["T2TeamID"].map(std_map).fillna(0.0)
        result["t1_massey_min"] = result["T1TeamID"].map(min_map).fillna(0.0)
        result["t2_massey_min"] = result["T2TeamID"].map(min_map).fillna(0.0)

        # Force zeros for Women's pairs — Massey data does not cover Women's teams
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD
        massey_raw_cols = [
            "t1_massey_mean", "t2_massey_mean",
            "t1_massey_std", "t2_massey_std",
            "t1_massey_min", "t2_massey_min",
        ]
        result.loc[is_womens, massey_raw_cols] = 0.0

        result["massey_mean_diff"] = result["t1_massey_mean"] - result["t2_massey_mean"]
        result["massey_std_diff"] = result["t1_massey_std"] - result["t2_massey_std"]
        result["massey_min_diff"] = result["t1_massey_min"] - result["t2_massey_min"]

        # H2b: Map POM/SAG/MAS ranks onto T1/T2 and compute diffs
        result["t1_pom_rank"] = result["T1TeamID"].map(pom_map).fillna(0.0)
        result["t2_pom_rank"] = result["T2TeamID"].map(pom_map).fillna(0.0)
        result["t1_sag_rank"] = result["T1TeamID"].map(sag_map).fillna(0.0)
        result["t2_sag_rank"] = result["T2TeamID"].map(sag_map).fillna(0.0)
        result["t1_mas_rank"] = result["T1TeamID"].map(mas_map).fillna(0.0)
        result["t2_mas_rank"] = result["T2TeamID"].map(mas_map).fillna(0.0)

        massey_sys_cols = [
            "t1_pom_rank", "t2_pom_rank",
            "t1_sag_rank", "t2_sag_rank",
            "t1_mas_rank", "t2_mas_rank",
        ]
        result.loc[is_womens, massey_sys_cols] = 0.0

        result["massey_pom_diff"] = result["t1_pom_rank"] - result["t2_pom_rank"]
        result["massey_sag_diff"] = result["t1_sag_rank"] - result["t2_sag_rank"]
        result["massey_mas_diff"] = result["t1_mas_rank"] - result["t2_mas_rank"]

        return result[[
            "Season", "T1TeamID", "T2TeamID",
            "massey_mean_diff", "massey_std_diff", "massey_min_diff",
            "massey_pom_diff", "massey_sag_diff", "massey_mas_diff",
        ]]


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
                ])

            win_side = pd.DataFrame({
                "TeamID": df["WTeamID"].values,
                "FGM": df["WFGM"].values,
                "FGA": df["WFGA"].values,
                "Ast": df["WAst"].values,
                "TO": df["WTO"].values,
                "NetPts": (df["WScore"] - df["LScore"]).values,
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
                "NetPts": (df["LScore"] - df["WScore"]).values,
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
                TotalNetPts=("NetPts", "sum"),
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
            agg["net_pts"] = agg["TotalNetPts"] / agg["Games"].replace(0, np.nan)

            safe_fga3 = agg["FGA3"].replace(0, np.nan)
            safe_fta = agg["FTA"].replace(0, np.nan)
            safe_games = agg["Games"].replace(0, np.nan)
            agg["fg3_pct"] = agg["FGM3"] / safe_fga3
            agg["ft_pct"] = agg["FTM"] / safe_fta
            agg["def_reb"] = agg["DR"] / safe_games
            agg["blk"] = agg["Blk"] / safe_games
            agg["stl"] = agg["Stl"] / safe_games
            agg["pf"] = agg["PF"] / safe_games

            return agg[[
                "fg_pct", "assist_rate", "to_ratio", "net_pts",
                "fg3_pct", "ft_pct", "def_reb", "blk", "stl", "pf",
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
        ]

        # H4c: Late-season form diff columns
        if self.config.get("features", {}).get("use_late_season_form", True):
            for stat, alias in [("fg_pct", "late_fg_pct"), ("net_pts", "late_net_pts")]:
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

            return_cols += ["late_fg_pct_diff", "late_net_pts_diff"]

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
                "best_round", "final_four_count", "champion_count",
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
            champ_count = (
                season_wins[season_wins["season_wins"] == 6]
                .groupby("TeamID")
                .size()
                .rename("champion_count")
            )

            stats = pd.concat(
                [appearances, total_wins, total_games, best_round, ff_count, champ_count],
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
            "best_round", "final_four_count", "champion_count",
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
            "coach_tourney_appearances_diff", "coach_win_rate_diff", "coach_ff_count_diff",
        ]]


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
