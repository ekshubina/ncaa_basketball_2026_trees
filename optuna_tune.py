#!/usr/bin/env python3
"""
Optuna hyperparameter search for the NCAA Basketball 2026 pipeline.

Searches over LightGBM hyperparameters using the same feature set and
5-fold StratifiedKFold CV as the main pipeline.

Usage:
    python optuna_tune.py --config configs/baseline.yaml --n-trials 100
    python optuna_tune.py --config configs/baseline.yaml --n-trials 50 --output configs/tuned.yaml

Results are printed at the end. If --output is specified, writes a new YAML
config with the tuned model block (does not modify configs/baseline.yaml).
"""

import argparse
import sys
from copy import deepcopy

import numpy as np
import optuna
import yaml
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

from src.data_loader import load_data
from src.feature_builder import build_features
from run_pipeline import build_training_pairs

# Suppress optuna's verbose per-trial logging
optuna.logging.set_verbosity(optuna.logging.WARNING)

_EXCLUDED = {"Season", "T1TeamID", "T2TeamID", "label", "seed_bucket"}


def objective(trial: optuna.Trial, X, y, groups, cv_folds: int, random_seed: int,
              use_ensemble: bool = False, ensemble_lgbm_weight: float = 0.75) -> float:
    params = {
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 25),
        "n_estimators": trial.suggest_int("n_estimators", 150, 800),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0, log=True),
        "max_depth": trial.suggest_int("max_depth", 4, 8),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 1.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.1),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "random_state": random_seed,
        "verbose": -1,
    }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)
    briers = []
    for _, (train_idx, val_idx) in enumerate(skf.split(X, np.asarray(groups))):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        y_prob = np.asarray(model.predict_proba(X_val))[:, 1]
        if use_ensemble:
            from sklearn.linear_model import LogisticRegression
            lr = LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed)
            lr.fit(X_train, y_train)
            y_prob_lr = np.asarray(lr.predict_proba(X_val))[:, 1]
            y_prob = ensemble_lgbm_weight * y_prob + (1 - ensemble_lgbm_weight) * y_prob_lr
        briers.append(brier_score_loss(y_val, y_prob))

    return float(np.mean(briers))


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--n-trials", type=int, default=150)
    parser.add_argument("--output", default="configs/tuned.yaml",
                        help="Path to write the tuned YAML config")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"Loading data from {config['data_dir']} ...")
    data = load_data(config)

    print("Building training pairs ...")
    pairs = build_training_pairs(data, config)

    print("Building feature matrix ...")
    feature_matrix = build_features(data, pairs, config, label_col="label")
    feature_matrix["seed_bucket"] = (
        feature_matrix["t1_seed"].div(4).apply(np.floor).clip(0, 4).fillna(4).astype(int)
    )
    _EXCLUDED.update(config.get("disabled_features", []))
    feature_cols = [
        c for c in feature_matrix.columns
        if c not in _EXCLUDED and __import__("pandas").api.types.is_numeric_dtype(feature_matrix[c])
    ]
    X = feature_matrix[feature_cols]
    y = feature_matrix["label"].values
    groups = feature_matrix["seed_bucket"].values

    cv_folds = config.get("cv_folds", 5)
    random_seed = config.get("random_seed", 42)
    use_ensemble = config.get("model", {}).get("use_ensemble", False)
    ensemble_lgbm_weight = config.get("model", {}).get("ensemble_lgbm_weight", 0.75)
    if use_ensemble:
        print(f"  Ensemble blend active: LightGBM {ensemble_lgbm_weight:.0%} + LR {1-ensemble_lgbm_weight:.0%}")

    print(f"\nStarting Optuna search: {args.n_trials} trials, {cv_folds}-fold CV ...")
    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: objective(trial, X, y, groups, cv_folds, random_seed,
                                use_ensemble=use_ensemble,
                                ensemble_lgbm_weight=ensemble_lgbm_weight),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    best = study.best_trial
    print(f"\n{'='*60}")
    print(f"Best CV Brier: {best.value:.4f}")
    print("Best params:")
    for k, v in best.params.items():
        print(f"  {k}: {v}")

    # Write tuned config
    tuned_config = deepcopy(config)
    tuned_config["model"].update(best.params)
    # max_depth and reg_alpha are now searched, no setdefault needed

    with open(args.output, "w") as f:
        yaml.dump(tuned_config, f, default_flow_style=False, sort_keys=False)
    print(f"\nTuned config written to {args.output}")
    print(f"Run: python run_pipeline.py --config {args.output} --note 'phase4-optuna'")


if __name__ == "__main__":
    main()
