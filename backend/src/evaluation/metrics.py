"""평가 지표 — Quadratic Weighted Kappa (대회 공식 지표)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def quadratic_weighted_kappa(y_true, y_pred) -> float:
    """QWK. 순서형 오차에 이차 가중 — 인접 등급 오분류에 관대, 먼 오분류에 큰 페널티."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def report_metrics(y_true, y_pred) -> dict:
    """QWK + 보조 지표(MAE, 정확도, 혼동행렬)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "accuracy": float(np.mean(y_true == y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
