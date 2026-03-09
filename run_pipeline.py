#!/usr/bin/env python3
"""
NCAA Basketball 2026 - Baseline Pipeline Orchestrator
Usage: python run_pipeline.py --config configs/baseline.yaml
"""

import argparse
import sys
import time

import pandas as pd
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

    result = pd.concat(frames, ignore_index=True)

    counts = result["label"].value_counts()
    print(f"  Training pairs label distribution:\n{counts.to_string()}")
    assert len(counts) == 2, "label column has fewer than 2 classes — check input data"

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
    args = parser.parse_args()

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
        model, mean_brier, feature_cols = train_and_evaluate(feature_matrix, config)
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 4: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Stage 5 — Write Submission
    # ------------------------------------------------------------------
    print("\n=== Stage 5: Write Submission ===")
    try:
        t0 = time.time()
        write_submission(model, feature_cols, data, config)
        print(f"  [{time.time() - t0:.1f}s]")
    except Exception as exc:
        print(f"ERROR in Stage 5: {exc}")
        sys.exit(1)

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
