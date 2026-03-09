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
        else:
            mean_map = std_map = min_map = pd.Series(dtype=float)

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

        return result[[
            "Season", "T1TeamID", "T2TeamID",
            "massey_mean_diff", "massey_std_diff", "massey_min_diff",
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
                return pd.DataFrame(columns=["fg_pct", "assist_rate", "to_ratio", "net_pts"])

            win_side = pd.DataFrame({
                "TeamID": df["WTeamID"].values,
                "FGM": df["WFGM"].values,
                "FGA": df["WFGA"].values,
                "Ast": df["WAst"].values,
                "TO": df["WTO"].values,
                "NetPts": (df["WScore"] - df["LScore"]).values,
            })
            lose_side = pd.DataFrame({
                "TeamID": df["LTeamID"].values,
                "FGM": df["LFGM"].values,
                "FGA": df["LFGA"].values,
                "Ast": df["LAst"].values,
                "TO": df["LTO"].values,
                "NetPts": (df["LScore"] - df["WScore"]).values,
            })
            combined = pd.concat([win_side, lose_side], ignore_index=True)

            agg = combined.groupby("TeamID").agg(
                FGM=("FGM", "sum"),
                FGA=("FGA", "sum"),
                Ast=("Ast", "sum"),
                TO=("TO", "sum"),
                TotalNetPts=("NetPts", "sum"),
                Games=("NetPts", "count"),
            )

            safe_fga = agg["FGA"].replace(0, np.nan)
            agg["fg_pct"] = agg["FGM"] / safe_fga
            agg["assist_rate"] = agg["Ast"] / safe_fga
            agg["to_ratio"] = agg["TO"] / safe_fga
            agg["net_pts"] = agg["TotalNetPts"] / agg["Games"].replace(0, np.nan)

            return agg[["fg_pct", "assist_rate", "to_ratio", "net_pts"]].fillna(0.0)

        m_stats = compute_team_stats(m_df_s)
        w_stats = compute_team_stats(w_df_s)

        result = pairs[["Season", "T1TeamID", "T2TeamID"]].copy()
        is_womens = result["T1TeamID"] >= _WOMENS_ID_THRESHOLD

        for stat in ["fg_pct", "assist_rate", "to_ratio", "net_pts"]:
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

        return result[[
            "Season", "T1TeamID", "T2TeamID",
            "fg_pct_diff", "assist_rate_diff", "to_ratio_diff", "net_pts_diff",
        ]]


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
