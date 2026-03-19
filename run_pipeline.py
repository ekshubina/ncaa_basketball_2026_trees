#!/usr/bin/env python3
"""
NCAA Basketball 2026 - Baseline Pipeline Orchestrator
Usage: python run_pipeline.py --config configs/baseline.yaml [--note "description"]
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import yaml

from src.data_loader import load_data, DataBundle
from src.feature_builder import build_features
from src.model import train_and_evaluate
from src.submitter import write_submission


def build_training_pairs(data: DataBundle, config: dict) -> pd.DataFrame:
    """Build canonical training pairs from historical tournament results.

    For each game in Men's and Women's tournament compact results, produces
    ONE row with canonical ordering: T1TeamID = lower ID, T2TeamID = higher ID.
    label = 1 if the lower-ID team (T1) won, else 0.

    This ordering matches the Kaggle submission format exactly.
    """
    frames = []

    for key in ("m_tourney_compact", "w_tourney_compact"):
        df = data[key].copy()

        t1 = df[["WTeamID", "LTeamID"]].min(axis=1)
        t2 = df[["WTeamID", "LTeamID"]].max(axis=1)
        label = (df["WTeamID"] == t1).astype(int)

        pairs = pd.DataFrame({
            "Season": df["Season"].values,
            "T1TeamID": t1.values,
            "T2TeamID": t2.values,
            "label": label.values,
        })
        frames.append(pairs)

    canonical = pd.concat(frames, ignore_index=True)

    # Symmetric pairs: mirror every row so the model sees both orderings.
    # All feature diffs will be sign-flipped, enforcing exact 50/50 class balance.
    mirror = pd.DataFrame({
        "Season": canonical["Season"].values,
        "T1TeamID": canonical["T2TeamID"].values,
        "T2TeamID": canonical["T1TeamID"].values,
        "label": 1 - canonical["label"].values,
    })
    result = pd.concat([canonical, mirror], ignore_index=True)

    counts = result["label"].value_counts()
    print(f"  Training pairs label distribution:\n{counts.to_string()}")
    assert len(counts) == 2, "label column has fewer than 2 classes — check input data"
    assert counts[0] == counts[1], (
        f"Symmetric pairs must produce exactly 50/50 label split, got {counts.to_dict()}"
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NCAA Basketball 2026 baseline pipeline"
    )
    parser.add_argument(
        "--config",
        default="configs/baseline.yaml",
        help="Path to YAML config file (default: configs/baseline.yaml)",
    )
    parser.add_argument(
        "--note",
        default="",
        help="Optional annotation saved with this run in the history log.",
    )
    args = parser.parse_args()

    pipeline_start = time.time()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    print(f"Loaded config: {args.config}")

    # ------------------------------------------------------------------
    # Stage 1 — Load Data
    # ------------------------------------------------------------------
    print("\n=== Stage 1: Load Data ===")
    try:
        t0 = time.time()
        data = load_data(config)
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 1: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 2 — Build Training Pairs
    # ------------------------------------------------------------------
    print("\n=== Stage 2: Build Training Pairs ===")
    try:
        t0 = time.time()
        training_pairs = build_training_pairs(data, config)
        n_training_pairs = len(training_pairs)
        print(f"  Training pairs shape: {training_pairs.shape}")
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 2: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 3 — Build Training Features
    # ------------------------------------------------------------------
    print("\n=== Stage 3: Build Training Features ===")
    try:
        t0 = time.time()
        feature_matrix = build_features(data, training_pairs, config, label_col="label")
        feature_matrix_shape = list(feature_matrix.shape)
        print(f"  Feature matrix shape: {feature_matrix.shape}")
        print(f"  Columns: {list(feature_matrix.columns)}")
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 3: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 4 — Train & Evaluate
    # ------------------------------------------------------------------
    print("\n=== Stage 4: Train & Evaluate ===")
    try:
        t0 = time.time()
        model, mean_brier, feature_cols, fold_briers = train_and_evaluate(feature_matrix, config)
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 4: {exc}")
        sys.exit(1)

    # Feature importance (gain) printout
    try:
        if isinstance(model, dict):
            lgbm_ref = model.get("mens", model.get("lgbm", next(iter(model.values()))))
        else:
            lgbm_ref = model
        importances = lgbm_ref._lgbm.booster_.feature_importance(importance_type="gain")
        sorted_idx = np.argsort(importances)[::-1]
        top_gain = importances[sorted_idx[0]] if len(sorted_idx) > 0 else 1
        print("\n=== Feature Importances (gain) ===")
        for rank, idx in enumerate(sorted_idx, 1):
            pct = 100.0 * importances[idx] / max(top_gain, 1)
            flag = "  *** PRUNE CANDIDATE" if pct < 1.0 else ""
            print(f"  {rank:2d}. {feature_cols[idx]:<35s} {importances[idx]:8.1f} ({pct:.1f}%){flag}")
    except Exception as exc:
        print(f"  (Feature importance unavailable: {exc})")

    # ------------------------------------------------------------------
    # Stage 5 — Write Submission
    # ------------------------------------------------------------------
    print("\n=== Stage 5: Write Submission ===")
    submission_file = ""
    try:
        t0 = time.time()
        submission_file = write_submission(model, feature_cols, data, config)
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 5: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Log run to history
    # ------------------------------------------------------------------
    wall_time = round(time.time() - pipeline_start, 1)
    try:
        lgbm_model = model["mens"]._lgbm if isinstance(model, dict) else model._lgbm
        raw_importances = lgbm_model.booster_.feature_importance(importance_type="gain")
        feature_importances_dict = dict(zip(feature_cols, [float(v) for v in raw_importances]))
    except Exception:
        feature_importances_dict = {}

    run_record = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": args.note,
        "config": args.config,
        "mean_brier": round(mean_brier, 6),
        "fold_briers": [round(b, 6) for b in fold_briers],
        "features": feature_cols,
        "feature_flags": config.get("features", {}),
        "model_params": config.get("model", {}),
        "cv_folds": config.get("cv_folds", 5),
        "training_pairs": n_training_pairs,
        "feature_matrix_shape": feature_matrix_shape,
        "wall_time_s": wall_time,
        "submission_file": str(submission_file),
        "feature_importances": feature_importances_dict,
    }
    os.makedirs("outputs", exist_ok=True)
    history_path = os.path.join("outputs", "run_history.jsonl")
    with open(history_path, "a") as fh:
        fh.write(json.dumps(run_record) + "\n")
    print(f"  Run logged to {history_path}")

    # ------------------------------------------------------------------
    # Final Check
    # ------------------------------------------------------------------
    warn_threshold = config.get("warn_threshold", 0.1930)
    if mean_brier > warn_threshold:
        print(
            f"\nWARNING: CV Brier score {mean_brier:.4f} exceeds threshold "
            f"{warn_threshold:.4f}"
        )
        sys.exit(1)

    print(f"\nPipeline complete. CV Brier: {mean_brier:.4f} (threshold: {warn_threshold})")


if __name__ == "__main__":
    main()
