#!/usr/bin/env python3
"""
Show a summary table of all past pipeline runs.

Usage:
    python show_history.py            # show all runs
    python show_history.py --last 10  # show 10 most recent runs
    python show_history.py --detail   # include per-fold scores & features
"""

import argparse
import json
import sys
from pathlib import Path

HISTORY_FILE = Path("outputs/run_history.jsonl")
BASELINE_BRIER = 0.1930  # seed-only baseline for reference


def load_runs():
    if not HISTORY_FILE.exists():
        print(f"No history file found at {HISTORY_FILE}. Run the pipeline first.")
        sys.exit(0)
    runs = []
    with open(HISTORY_FILE) as fh:
        for line in fh:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def format_delta(brier, best_brier):
    """Return brier delta vs best run, with sign."""
    delta = brier - best_brier
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.4f}"


def flag_summary(flags: dict) -> str:
    short = {
        "use_massey": "M",
        "use_box_score": "B",
        "use_tourney_history": "H",
        "use_coach_history": "C",
        "use_late_season_form": "L",
    }
    return "".join(v for k, v in short.items() if flags.get(k, False))


def print_table(runs, detail=False):
    best_brier = min(r["mean_brier"] for r in runs)
    width_note = max((len(r.get("note", "") or "-") for r in runs), default=4)
    width_note = max(width_note, 4)

    header = (
        f"{'#':>3}  {'Timestamp (UTC)':<20}  {'Note':<{width_note}}  "
        f"{'Brier':>7}  {'vs best':>8}  {'vs baseline':>12}  {'Features':<8}  "
        f"{'Pairs':>6}  {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))

    for i, r in enumerate(runs, 1):
        note = r.get("note") or "-"
        brier = r["mean_brier"]
        vs_best = format_delta(brier, best_brier)
        vs_baseline = format_delta(brier, BASELINE_BRIER)
        flags = flag_summary(r.get("feature_flags", {}))
        marker = " *" if brier == best_brier else "  "

        print(
            f"{i:>3}{marker} {r['timestamp']:<20}  {note:<{width_note}}  "
            f"{brier:>7.4f}  {vs_best:>8}  {vs_baseline:>12}  {flags:<8}  "
            f"{r.get('training_pairs', '?'):>6}  {r.get('wall_time_s', '?'):>7}"
        )

        if detail:
            folds = r.get("fold_briers", [])
            fold_str = "  folds: " + "  ".join(f"{b:.4f}" for b in folds)
            print(fold_str)
            feats = r.get("features", [])
            print(f"  features: {', '.join(feats)}")

    print()
    print(f"  * = best run  |  baseline (seeds only) = {BASELINE_BRIER}")


def main():
    parser = argparse.ArgumentParser(description="Show NCAA pipeline run history")
    parser.add_argument("--last", type=int, default=None, metavar="N",
                        help="Show only the N most recent runs")
    parser.add_argument("--detail", action="store_true",
                        help="Show per-fold Brier scores and feature list")
    args = parser.parse_args()

    runs = load_runs()

    if args.last:
        runs = runs[-args.last:]

    print(f"\nRun history — {len(runs)} run(s) shown\n")
    print_table(runs, detail=args.detail)


if __name__ == "__main__":
    main()
