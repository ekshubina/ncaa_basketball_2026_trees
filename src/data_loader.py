"""Data loader for the NCAA basketball prediction pipeline.

Reads all required CSVs from the configured data directory and returns
them as a keyed DataBundle dict for downstream feature builders.
"""

import os

import pandas as pd

# Type alias: logical name → raw DataFrame
DataBundle = dict[str, pd.DataFrame]

# Mapping from logical key to CSV filename
_CSV_MAP: dict[str, str] = {
    "m_compact": "MRegularSeasonCompactResults.csv",
    "m_detailed": "MRegularSeasonDetailedResults.csv",
    "w_compact": "WRegularSeasonCompactResults.csv",
    "w_detailed": "WRegularSeasonDetailedResults.csv",
    "massey": "MMasseyOrdinals.csv",
    "m_seeds": "MNCAATourneySeeds.csv",
    "w_seeds": "WNCAATourneySeeds.csv",
    "m_tourney_compact": "MNCAATourneyCompactResults.csv",
    "w_tourney_compact": "WNCAATourneyCompactResults.csv",
    "m_coaches": "MTeamCoaches.csv",
    "m_teams": "MTeams.csv",
    "w_teams": "WTeams.csv",
    "m_conf_tourney": "MConferenceTourneyGames.csv",
    "submission_stage1": "SampleSubmissionStage1.csv",
    "submission_stage2": "SampleSubmissionStage2.csv",
}


def load_data(config: dict) -> DataBundle:
    """Read all required CSVs and return them as a DataBundle.

    No filtering is applied here — all rows are returned as-is.
    Filtering to tournament-legal date ranges is feature_builder's job.

    Args:
        config: Pipeline config dict, must contain "data_dir" key.

    Returns:
        DataBundle mapping logical names to raw DataFrames.
    """
    data_dir: str = config["data_dir"]
    bundle: DataBundle = {}

    for key, filename in _CSV_MAP.items():
        path = os.path.join(data_dir, filename)
        df = pd.read_csv(path)
        bundle[key] = df
        print(f"[data_loader] {key}: {len(df):,} rows  ({filename})")

    # Both m_detailed and w_detailed share identical column schemas:
    # Season, DayNum, WTeamID, WScore, LTeamID, LScore, WLoc, NumOT,
    # WFGM, WFGA, WFGM3, WFGA3, WFTM, WFTA, WOR, WDR, WAst, WTO, WStl, WBlk, WPF,
    # LFGM, LFGA, LFGM3, LFGA3, LFTM, LFTA, LOR, LDR, LAst, LTO, LStl, LBlk, LPF
    # No column renaming or alignment is needed.
    assert list(bundle["m_detailed"].columns) == list(bundle["w_detailed"].columns), (
        "m_detailed and w_detailed column schemas have diverged — check source CSVs"
    )

    return bundle
