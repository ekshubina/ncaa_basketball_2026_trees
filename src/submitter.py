"""Submitter for the NCAA basketball prediction pipeline.

Loads the appropriate SampleSubmission CSV, builds an inference feature matrix,
generates calibrated win-probability predictions, and writes a Kaggle-formatted
submission file to outputs/submission_YYYYMMDD.csv.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_builder import build_features


def write_submission(model, feature_cols: list, data: dict, config: dict) -> Path:
    """Build and write a Kaggle submission CSV.

    Args:
        model:        Fitted LGBMClassifier returned by train_and_evaluate().
        feature_cols: Ordered list of feature column names used during training.
        data:         DataBundle returned by load_data().
        config:       Pipeline config dict; must contain "submission_stage" (1 or 2).

    Returns:
        Path to the written submission CSV.
    """
    stage = config.get("submission_stage", 1)
    key = "submission_stage1" if stage == 1 else "submission_stage2"
    sub_df = data[key].copy()

    # Parse "SSSS_TeamA_TeamB" → Season, T1TeamID, T2TeamID (lower ID is always TeamA)
    parsed = sub_df["ID"].str.split("_", expand=True)
    inference_pairs = pd.DataFrame({
        "Season": parsed[0].astype(int),
        "T1TeamID": parsed[1].astype(int),
        "T2TeamID": parsed[2].astype(int),
    })

    # Build inference feature matrix — label_col=None signals no label present
    feature_matrix = build_features(data, inference_pairs, config, label_col=None)

    # Select only the columns used during training, preserving order
    X_inf = feature_matrix[feature_cols].values

    # Predict P(T1 wins) and clip to avoid extreme log-loss penalty
    proba = model.predict_proba(X_inf)[:, 1]
    proba = np.clip(proba, 0.025, 0.975)

    # Reconstruct IDs in "SSSS_lowerID_higherID" format (T1TeamID < T2TeamID by convention)
    ids = (
        feature_matrix["Season"].astype(str)
        + "_"
        + feature_matrix["T1TeamID"].astype(str)
        + "_"
        + feature_matrix["T2TeamID"].astype(str)
    )

    output_df = pd.DataFrame({"ID": ids.values, "Pred": proba})

    Path("outputs").mkdir(exist_ok=True)
    today = date.today().strftime("%Y%m%d")
    output_path = Path("outputs") / f"submission_{today}.csv"
    output_df.to_csv(output_path, index=False)

    print(f"Submission written to {output_path} ({len(output_df)} rows)")
    return output_path
