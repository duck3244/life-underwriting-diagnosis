"""모델 학습 — GBDT(앙상블) 회귀 + OOF 임계값 최적화 (TECH_REVIEW.md §11).

- 순서형 타깃을 회귀(RMSE)로 학습
- 앙상블: NaN-native GBDT 멤버(catboost/xgboost/histgbm)의 OOF 예측 평균
- StratifiedKFold OOF 예측 → 누수 없이 임계값 fit
- 최종 모델(들)은 전체 데이터로 재학습 후 저장
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


# ----------------------------------------------------------------- 모델 팩토리
def _make_one(spec: dict, config: dict, valid: bool):
    """단일 회귀 모델 생성. spec={'type':..., 'params':{...}}."""
    t = spec["type"]
    # 기본 파라미터: config['model'][type] + spec 오버라이드
    params = dict(config["model"].get(t, {}))
    params.update(spec.get("params", {}))

    if t == "catboost":
        from catboost import CatBoostRegressor
        if not valid:
            params.pop("early_stopping_rounds", None)
        return CatBoostRegressor(**params)
    if t == "xgboost":
        from xgboost import XGBRegressor
        if not valid:
            params.pop("early_stopping_rounds", None)
        return XGBRegressor(**params)
    if t == "histgbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(**params)
    if t == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params)
    raise ValueError(f"지원하지 않는 model type: {t}")


def get_specs(config: dict) -> list[dict]:
    """앙상블이면 members, 아니면 단일 model.type."""
    m = config["model"]
    if m.get("ensemble"):
        return list(m["members"])
    return [{"type": m["type"]}]


def _fit(model, X_tr, y_tr, X_val=None, y_val=None):
    """모델 유형 무관 학습 래퍼 (early stopping 지원 시 eval_set 전달)."""
    if X_val is not None:
        if type(model).__name__ == "LGBMRegressor":
            from lightgbm import early_stopping, log_evaluation
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                      callbacks=[early_stopping(150, verbose=False), log_evaluation(0)])
            return model
        try:
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
            return model
        except TypeError:
            pass
    model.fit(X_tr, y_tr)
    return model


# --------------------------------------------------------------------- 학습
def train_oof(X: pd.DataFrame, y: pd.Series, config: dict):
    """앙상블 멤버별 OOF 회귀 예측을 평균 → 임계값 학습/평가용.

    Returns
    -------
    oof_pred : np.ndarray  (멤버 평균 OOF 연속 예측)
    member_oof : dict[str, np.ndarray]  (멤버별 OOF, 진단용)
    """
    cv = config["cv"]
    specs = get_specs(config)
    skf = StratifiedKFold(
        n_splits=cv["n_splits"], shuffle=cv["shuffle"], random_state=cv["random_seed"]
    )
    y_arr = y.values
    member_oof = {s["type"] + f"_{i}": np.zeros(len(X)) for i, s in enumerate(specs)}

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y_arr), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y_arr[tr_idx], y_arr[val_idx]
        for i, spec in enumerate(specs):
            model = _make_one(spec, config, valid=True)
            _fit(model, X_tr, y_tr, X_val, y_val)
            member_oof[spec["type"] + f"_{i}"][val_idx] = model.predict(X_val)
        print(f"  [fold {fold}/{cv['n_splits']}] {len(specs)}개 멤버 완료")

    oof_pred = np.mean(list(member_oof.values()), axis=0)
    return oof_pred, member_oof


def train_full(X: pd.DataFrame, y: pd.Series, config: dict):
    """전체 데이터로 최종 모델(앙상블 멤버 전부) 학습. 리스트 반환."""
    specs = get_specs(config)
    models = []
    for spec in specs:
        model = _make_one(spec, config, valid=False)
        _fit(model, X, y.values)
        models.append(model)
    return models


def fit_stacker(member_oof: dict, y: pd.Series, config: dict):
    """Ridge 스태킹 메타모델. 멤버 OOF(누수 안전)에 cross_val_predict로 메타 OOF 생성.

    Returns
    -------
    meta : fitted Ridge (전체 OOF로 학습, 추론용)
    meta_oof : np.ndarray (누수 안전 메타 OOF 예측)
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    M = np.column_stack(list(member_oof.values()))
    cv = config["cv"]
    skf = StratifiedKFold(cv["n_splits"], shuffle=cv["shuffle"], random_state=cv["random_seed"])
    meta = Ridge(alpha=1.0)
    meta_oof = cross_val_predict(meta, M, y.values, cv=skf)
    meta.fit(M, y.values)   # 추론용 전체 학습
    return meta, meta_oof


def predict_ensemble(models: list, X: pd.DataFrame, meta=None) -> np.ndarray:
    """앙상블 예측. meta가 있으면 Ridge 스태킹, 없으면 단순평균."""
    preds = np.column_stack([m.predict(X) for m in models])
    if meta is not None:
        return meta.predict(preds)
    return preds.mean(axis=1)


def save_artifacts(models, thresholds: np.ndarray, preprocessor, config: dict, meta=None):
    """모델(들) + 임계값 + 전처리기 + (선택)메타 저장."""
    import joblib

    out = Path(config["paths"]["model_dir"])
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, out / "model.joblib")          # list[Regressor]
    np.save(out / "thresholds.npy", thresholds)
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    joblib.dump(meta, out / "meta.joblib")             # None 가능
    tag = "Ridge 스태킹" if meta is not None else "단순평균"
    print(f"  아티팩트 저장 → {out}/ (멤버 {len(models)}개, blend={tag})")
