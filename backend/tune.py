"""Optuna 하이퍼파라미터 튜닝 — QWK 목적함수.

각 GBDT(catboost/xgboost/lightgbm)를 80/20 분할 + 임계값 최적화 QWK로 튜닝.
best params를 configs/config_tuned.yaml 로 저장(멤버 4개: +lightgbm).

실행: python tune.py --trials 30
"""
from __future__ import annotations

import argparse
import copy

import numpy as np
import optuna
import yaml
from sklearn.model_selection import train_test_split

from src.data.load import load_config, load_raw, split_xy
from src.evaluation.metrics import quadratic_weighted_kappa
from src.evaluation.thresholds import OptimizedRounder
from src.features.preprocess import PrudentialPreprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_CLASSES = 8
TUNE_CAP = 2500  # 튜닝 시 부스팅 상한(early stopping으로 보통 더 빨리 멈춤)


def _val_qwk(model, X_val, y_val) -> float:
    pred = model.predict(X_val)
    r = OptimizedRounder(n_classes=N_CLASSES, n_restarts=3).fit(pred, y_val)
    return quadratic_weighted_kappa(y_val, r.predict(pred))


def make_objective(mtype, X_tr, y_tr, X_val, y_val):
    def objective(trial: optuna.Trial) -> float:
        if mtype == "catboost":
            from catboost import CatBoostRegressor
            params = dict(
                iterations=TUNE_CAP, loss_function="RMSE", nan_mode="Min",
                random_seed=42, verbose=0, early_stopping_rounds=120,
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                depth=trial.suggest_int("depth", 5, 8),
                l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                random_strength=trial.suggest_float("random_strength", 0.5, 5.0),
                bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0),
            )
            m = CatBoostRegressor(**params)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
        elif mtype == "xgboost":
            from xgboost import XGBRegressor
            params = dict(
                n_estimators=TUNE_CAP, tree_method="hist", eval_metric="rmse",
                verbosity=0, random_state=42, early_stopping_rounds=120,
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                max_depth=trial.suggest_int("max_depth", 5, 8),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
                reg_alpha=trial.suggest_float("reg_alpha", 0.0, 2.0),
            )
            m = XGBRegressor(**params)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        elif mtype == "lightgbm":
            from lightgbm import LGBMRegressor, early_stopping, log_evaluation
            params = dict(
                n_estimators=TUNE_CAP, random_state=42, verbosity=-1,
                learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                num_leaves=trial.suggest_int("num_leaves", 31, 255),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                subsample_freq=1,
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.0, 5.0),
            )
            m = LGBMRegressor(**params)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[early_stopping(120, verbose=False), log_evaluation(0)])
        else:
            raise ValueError(mtype)
        return _val_qwk(m, X_val, y_val)

    return objective


def main(config_path: str, trials: int):
    config = load_config(config_path)
    df = load_raw(config, "train")
    X_raw, y, _ = split_xy(df, config)
    pre = PrudentialPreprocessor(config)
    X = pre.fit_transform(X_raw, y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"튜닝 데이터: train {X_tr.shape}, val {X_val.shape}")

    best = {}
    for mtype in ["catboost", "xgboost", "lightgbm"]:
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(make_objective(mtype, X_tr, y_tr.values, X_val, y_val.values),
                       n_trials=trials, show_progress_bar=False)
        best[mtype] = study.best_params
        print(f"  [{mtype}] best val QWK = {study.best_value:.4f} | {study.best_params}")

    # tuned config 작성 (멤버 4개: +lightgbm + histgbm 유지)
    tuned = copy.deepcopy(config)
    tuned["model"]["ensemble"] = True
    tuned["model"]["members"] = [{"type": t} for t in
                                 ["catboost", "xgboost", "lightgbm", "histgbm"]]
    # catboost
    tuned["model"]["catboost"] = dict(
        iterations=5000, loss_function="RMSE", nan_mode="Min",
        random_seed=42, verbose=0, early_stopping_rounds=200, **best["catboost"])
    # xgboost
    tuned["model"]["xgboost"] = dict(
        n_estimators=5000, tree_method="hist", eval_metric="rmse",
        verbosity=0, random_state=42, early_stopping_rounds=200, **best["xgboost"])
    # lightgbm
    tuned["model"]["lightgbm"] = dict(
        n_estimators=5000, random_state=42, verbosity=-1,
        subsample_freq=1, **best["lightgbm"])
    # histgbm 유지(기존 블록)

    out = "configs/config_tuned.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(tuned, f, allow_unicode=True, sort_keys=False)
    print(f"튜닝 config 저장 → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--trials", type=int, default=30)
    args = p.parse_args()
    main(args.config, args.trials)
