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

    use_gender_split = config.get("model", {}).get("use_gender_split", False)
    if use_gender_split and isinstance(model, dict):
        is_womens = feature_matrix["T1TeamID"] >= 3000
        proba = np.zeros(len(feature_matrix))

        mens_mask = ~is_womens
        if mens_mask.any():
            X_mens = feature_matrix.loc[mens_mask, feature_cols]
            proba[mens_mask.values] = model["mens"].predict_proba(X_mens)[:, 1]

        womens_mask = is_womens
        if womens_mask.any():
            womens_feature_cols = model.get("womens_feature_cols", feature_cols)
            X_womens = feature_matrix.loc[womens_mask, womens_feature_cols]
            proba[womens_mask.values] = model["womens"].predict_proba(X_womens)[:, 1]
    else:
        X_inf = feature_matrix[feature_cols]
        use_ensemble = config.get("model", {}).get("use_ensemble", False)
        if use_ensemble and isinstance(model, dict) and "lgbm" in model:
            w = model.get("ensemble_lgbm_weight", 0.75)
            proba_lgbm = model["lgbm"].predict_proba(X_inf)[:, 1]
            proba_lr = np.asarray(model["lr"].predict_proba(X_inf))[:, 1]
            if model.get("use_xgboost_blend", False) and "xgb" in model:
                proba_xgb = np.asarray(model["xgb"].predict_proba(X_inf))[:, 1]
                r = (1 - w) / 2
                proba = w * proba_lgbm + r * proba_lr + r * proba_xgb
            elif model.get("use_catboost_blend", False) and "catboost" in model:
                proba_cat = np.asarray(model["catboost"].predict_proba(X_inf.values))[:, 1]
                cat_w = model.get("catboost_weight", 0.2)
                lr_w = max(0.0, 1.0 - w - cat_w)
                proba = w * proba_lgbm + cat_w * proba_cat + lr_w * proba_lr
            else:
                proba = w * proba_lgbm + (1 - w) * proba_lr
        else:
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
