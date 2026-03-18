import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb


class _IsotonicCalibratedModel:
    """Thin wrapper: fitted LightGBM + isotonic regression calibrator.

    Equivalent to CalibratedClassifierCV(cv='prefit', method='isotonic'),
    which was removed in scikit-learn 1.6+.
    """

    def __init__(self, lgbm_model, isotonic_reg: IsotonicRegression) -> None:
        self._lgbm = lgbm_model
        self._iso = isotonic_reg

    def predict_proba(self, X):
        raw = np.asarray(self._lgbm.predict_proba(X))[:, 1]
        calibrated = self._iso.predict(raw)
        return np.column_stack([1 - calibrated, calibrated])


def train_and_evaluate(feature_matrix: pd.DataFrame, config: dict) -> tuple:
    """
    Train LGBMClassifier with stratified CV.

    Stratification is done on seed_bucket = (t1_seed // 4).clip(0, 4).fillna(4),
    which groups seeds 1-4, 5-8, 9-12, 13-16 into buckets 0-3 (4 = missing).

    Returns (fitted_model, mean_cv_brier_score, feature_cols, fold_briers).
    """
    _EXCLUDED = {"Season", "T1TeamID", "T2TeamID", "label", "seed_bucket"}
    _EXCLUDED.update(config.get("disabled_features", []))

    df = feature_matrix.copy()

    # Build stratification column
    df["seed_bucket"] = (
        df["t1_seed"].div(4).apply(np.floor).clip(0, 4).fillna(4).astype(int)
    )

    feature_cols = [
        c for c in df.columns
        if c not in _EXCLUDED and pd.api.types.is_numeric_dtype(df[c])
    ]

    X = df[feature_cols]
    y = df["label"].values
    groups = df["seed_bucket"].values

    use_recency_weights = config.get("model", {}).get("use_recency_weights", False)
    if use_recency_weights:
        season_min = df["Season"].min()
        sample_weight = (1.0 + 0.1 * (df["Season"] - season_min)).values
    else:
        sample_weight = None

    model_cfg = config.get("model", {})
    lgbm_params = {
        "n_estimators": model_cfg.get("n_estimators", 500),
        "learning_rate": model_cfg.get("learning_rate", 0.05),
        "max_depth": model_cfg.get("max_depth", 6),
        "num_leaves": model_cfg.get("num_leaves", 31),
        "min_child_samples": model_cfg.get("min_child_samples", 20),
        "subsample": model_cfg.get("subsample", 0.8),
        "colsample_bytree": model_cfg.get("colsample_bytree", 0.8),
        "reg_alpha": model_cfg.get("reg_alpha", 0.1),
        "reg_lambda": model_cfg.get("reg_lambda", 1.0),
        "random_state": config.get("random_seed", 42),
        "verbose": -1,
    }

    skf = StratifiedKFold(
        n_splits=config.get("cv_folds", 5),
        shuffle=True,
        random_state=config.get("random_seed", 42),
    )

    brier_scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, np.asarray(groups))):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        fold_model = lgb.LGBMClassifier(**lgbm_params)
        fold_model.fit(
            X_train, y_train,
            sample_weight=sample_weight[train_idx] if sample_weight is not None else None,
        )

        y_prob = np.asarray(fold_model.predict_proba(X_val))[:, 1]
        brier = brier_score_loss(y_val, y_prob)
        brier_scores.append(brier)
        print(f"  Fold {fold + 1}: Brier = {brier:.4f}")

    mean_brier = float(np.mean(brier_scores))
    print(f"  Mean CV Brier: {mean_brier:.4f}")

    final_model = lgb.LGBMClassifier(**lgbm_params)
    final_model.fit(X, y, sample_weight=sample_weight)  # X is a DataFrame — column names preserved

    # Isotonic calibration on full training set (cv='prefit' equivalent for sklearn 1.6+)
    raw_proba = np.asarray(final_model.predict_proba(X))[:, 1]
    iso_reg = IsotonicRegression(out_of_bounds="clip")
    iso_reg.fit(raw_proba, y)
    calibrated = _IsotonicCalibratedModel(final_model, iso_reg)

    return calibrated, mean_brier, feature_cols, brier_scores
