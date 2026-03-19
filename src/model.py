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

    use_gender_split = config.get("model", {}).get("use_gender_split", False)
    if use_gender_split:
        WOMENS_ZERO_FEATURES = {
            "massey_consensus_diff", "massey_spread_diff", "massey_pom_diff",
            "massey_sag_diff", "sos_diff", "coach_win_rate_diff"
        }
        feature_cols_w = [c for c in feature_cols if c not in WOMENS_ZERO_FEATURES]
        feature_cols_m = feature_cols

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
    if "min_split_gain" in model_cfg:
        lgbm_params["min_split_gain"] = model_cfg["min_split_gain"]
    if "bagging_freq" in model_cfg:
        lgbm_params["bagging_freq"] = model_cfg["bagging_freq"]

    use_ensemble = config.get("model", {}).get("use_ensemble", False)

    skf = StratifiedKFold(
        n_splits=config.get("cv_folds", 5),
        shuffle=True,
        random_state=config.get("random_seed", 42),
    )

    if use_gender_split:
        brier_scores = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, np.asarray(groups))):
            fold_train = df.iloc[train_idx]
            fold_val = df.iloc[val_idx]

            is_mens_train = fold_train["T1TeamID"] < 3000
            is_mens_val = fold_val["T1TeamID"] < 3000

            X_train_m = fold_train.loc[is_mens_train, feature_cols_m]
            y_train_m = fold_train.loc[is_mens_train, "label"].values
            X_val_m = fold_val.loc[is_mens_val, feature_cols_m]
            y_val_m = fold_val.loc[is_mens_val, "label"].values

            X_train_w = fold_train.loc[~is_mens_train, feature_cols_w]
            y_train_w = fold_train.loc[~is_mens_train, "label"].values
            X_val_w = fold_val.loc[~is_mens_val, feature_cols_w]
            y_val_w = fold_val.loc[~is_mens_val, "label"].values

            if sample_weight is not None:
                sw_train_m = sample_weight[train_idx][is_mens_train.values]
                sw_train_w = sample_weight[train_idx][~is_mens_train.values]
            else:
                sw_train_m = sw_train_w = None

            fold_model_m = lgb.LGBMClassifier(**lgbm_params)
            fold_model_w = lgb.LGBMClassifier(**lgbm_params)
            fold_model_m.fit(X_train_m, y_train_m, sample_weight=sw_train_m)
            fold_model_w.fit(X_train_w, y_train_w, sample_weight=sw_train_w)

            y_prob_m = np.asarray(fold_model_m.predict_proba(X_val_m))[:, 1]
            y_prob_w = np.asarray(fold_model_w.predict_proba(X_val_w))[:, 1]

            brier_m = brier_score_loss(y_val_m, y_prob_m)
            brier_w = brier_score_loss(y_val_w, y_prob_w)
            n_m, n_w = len(y_val_m), len(y_val_w)
            brier = (n_m * brier_m + n_w * brier_w) / (n_m + n_w)
            brier_scores.append(brier)
            print(f"  Fold {fold + 1}: Brier = {brier:.4f} (M={brier_m:.4f}, W={brier_w:.4f})")

        mean_brier = float(np.mean(brier_scores))
        print(f"  Mean CV Brier: {mean_brier:.4f}")

        mens_pos = (df["T1TeamID"] < 3000).values
        X_m = df.loc[df["T1TeamID"] < 3000, feature_cols_m]
        y_m = df.loc[df["T1TeamID"] < 3000, "label"].values
        X_w = df.loc[df["T1TeamID"] >= 3000, feature_cols_w]
        y_w = df.loc[df["T1TeamID"] >= 3000, "label"].values

        sw_m = sample_weight[mens_pos] if sample_weight is not None else None
        sw_w = sample_weight[~mens_pos] if sample_weight is not None else None

        mens_final = lgb.LGBMClassifier(**lgbm_params)
        womens_final = lgb.LGBMClassifier(**lgbm_params)
        mens_final.fit(X_m, y_m, sample_weight=sw_m)
        womens_final.fit(X_w, y_w, sample_weight=sw_w)

        raw_mens = np.asarray(mens_final.predict_proba(X_m))[:, 1]
        iso_mens = IsotonicRegression(out_of_bounds="clip").fit(raw_mens, y_m)
        calibrated_mens = _IsotonicCalibratedModel(mens_final, iso_mens)

        raw_womens = np.asarray(womens_final.predict_proba(X_w))[:, 1]
        iso_womens = IsotonicRegression(out_of_bounds="clip").fit(raw_womens, y_w)
        calibrated_womens = _IsotonicCalibratedModel(womens_final, iso_womens)

        model_out = {
            "mens": calibrated_mens,
            "womens": calibrated_womens,
            "womens_feature_cols": feature_cols_w,
        }
        return model_out, mean_brier, feature_cols_m, brier_scores

    brier_scores = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, np.asarray(groups))):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        fold_model = lgb.LGBMClassifier(**lgbm_params)
        fold_model.fit(
            X_train, y_train,
            sample_weight=sample_weight[train_idx] if sample_weight is not None else None,
        )

        y_prob_lgbm = np.asarray(fold_model.predict_proba(X_val))[:, 1]
        if use_ensemble:
            from sklearn.linear_model import LogisticRegression as LR
            lr_c = config.get("model", {}).get("lr_c", 1.0)
            lr_fold = LR(C=lr_c, max_iter=1000, random_state=config.get("random_seed", 42))
            lr_fold.fit(X_train, y_train)
            y_prob_lr = np.asarray(lr_fold.predict_proba(X_val))[:, 1]
            w = config.get("model", {}).get("ensemble_lgbm_weight", 0.75)
            use_xgb = config.get("model", {}).get("use_xgboost_blend", False)
            use_cat = config.get("model", {}).get("use_catboost_blend", False)
            if use_xgb:
                import xgboost as xgb_lib
                xgb_fold = xgb_lib.XGBClassifier(
                    n_estimators=300, learning_rate=0.05, max_depth=4,
                    use_label_encoder=False, eval_metric="logloss",
                    random_state=config.get("random_seed", 42), verbosity=0
                )
                xgb_fold.fit(X_train, y_train)
                y_prob_xgb = np.asarray(xgb_fold.predict_proba(X_val))[:, 1]
                r = (1 - w) / 2
                y_prob = w * y_prob_lgbm + r * y_prob_lr + r * y_prob_xgb
            elif use_cat:
                from catboost import CatBoostClassifier as _CatBoost
                cfg_seed = config.get("random_seed", 42)
                cat_fold = _CatBoost(
                    iterations=300, learning_rate=0.05, depth=4,
                    loss_function="Logloss", verbose=0, random_seed=cfg_seed,
                )
                cat_fold.fit(X_train.values, y_train)
                y_prob_cat = np.asarray(cat_fold.predict_proba(X_val.values))[:, 1]
                cat_w = config.get("model", {}).get("catboost_weight", 0.2)
                lr_w = max(0.0, 1.0 - w - cat_w)
                y_prob = w * y_prob_lgbm + cat_w * y_prob_cat + lr_w * y_prob_lr
            else:
                y_prob = w * y_prob_lgbm + (1 - w) * y_prob_lr
        else:
            y_prob = y_prob_lgbm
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

    use_ensemble = config.get("model", {}).get("use_ensemble", False)
    if use_ensemble:
        from sklearn.linear_model import LogisticRegression
        lr_c = config.get("model", {}).get("lr_c", 1.0)
        lr_model = LogisticRegression(
            C=lr_c, max_iter=1000, random_state=config.get("random_seed", 42)
        )
        lr_model.fit(X, y)
        ensemble_weight = config.get("model", {}).get("ensemble_lgbm_weight", 0.75)
        use_xgb = config.get("model", {}).get("use_xgboost_blend", False)
        use_cat = config.get("model", {}).get("use_catboost_blend", False)
        if use_xgb:
            import xgboost as xgb_lib
            xgb_model = xgb_lib.XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=4,
                use_label_encoder=False, eval_metric="logloss",
                random_state=config.get("random_seed", 42), verbosity=0
            )
            xgb_model.fit(X, y)
            return {
                "lgbm": calibrated,
                "lr": lr_model,
                "xgb": xgb_model,
                "ensemble_lgbm_weight": ensemble_weight,
                "use_xgboost_blend": True,
            }, mean_brier, feature_cols, brier_scores
        if use_cat:
            from catboost import CatBoostClassifier as _CatBoost
            cfg_seed = config.get("random_seed", 42)
            cat_model = _CatBoost(
                iterations=300, learning_rate=0.05, depth=4,
                loss_function="Logloss", verbose=0, random_seed=cfg_seed,
            )
            cat_model.fit(X.values, y)
            cat_w = config.get("model", {}).get("catboost_weight", 0.2)
            return {
                "lgbm": calibrated,
                "lr": lr_model,
                "catboost": cat_model,
                "ensemble_lgbm_weight": ensemble_weight,
                "catboost_weight": cat_w,
                "use_catboost_blend": True,
            }, mean_brier, feature_cols, brier_scores
        return {
            "lgbm": calibrated,
            "lr": lr_model,
            "ensemble_lgbm_weight": ensemble_weight,
        }, mean_brier, feature_cols, brier_scores

    return calibrated, mean_brier, feature_cols, brier_scores
