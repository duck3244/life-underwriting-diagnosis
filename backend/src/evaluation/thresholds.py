"""임계값 최적화 — TECH_REVIEW.md §10.Q4.

회귀 연속 예측값을 7개 cut-off로 8개 등급에 매핑하되, QWK가 최대가 되도록
임계값을 직접 최적화 (Nelder-Mead). 누수 방지를 위해 반드시 OOF 예측에 fit 할 것.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from scipy.optimize import minimize

from src.evaluation.metrics import quadratic_weighted_kappa


class OptimizedRounder:
    """연속 예측 → 순서형 등급 매핑 임계값 최적화기.

    n_classes=8 → 7개 경계(thresholds)를 QWK 최대화로 탐색.
    """

    def __init__(self, n_classes: int = 8, method: str = "Nelder-Mead",
                 n_restarts: int = 8, seed: int = 42):
        self.n_classes = n_classes
        self.method = method
        self.n_restarts = n_restarts
        self.seed = seed
        self.coef_: np.ndarray | None = None
        self.result_ = None
        self.best_qwk_: float | None = None

    def _digitize(self, X: np.ndarray, coef: np.ndarray) -> np.ndarray:
        bins = np.sort(coef)
        return np.digitize(X, bins) + 1  # 1..n_classes

    def _loss(self, coef: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        preds = self._digitize(X, coef)
        return -quadratic_weighted_kappa(y, preds)

    def fit(self, X, y, initial_coef: np.ndarray | None = None) -> "OptimizedRounder":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        loss = partial(self._loss, X=X, y=y)
        base = (initial_coef if initial_coef is not None
                else np.arange(1.5, self.n_classes - 0.5 + 1e-9))
        rng = np.random.default_rng(self.seed)

        best = None
        # 멀티-리스타트: 기본 + 지터 초기값으로 국소최적 탈출
        for r in range(max(1, self.n_restarts)):
            x0 = base if r == 0 else np.sort(base + rng.normal(0, 0.3, size=base.shape))
            res = minimize(loss, x0, method=self.method)
            if best is None or res.fun < best.fun:
                best = res
        self.result_ = best
        self.coef_ = np.sort(best.x)
        self.best_qwk_ = float(-best.fun)
        return self

    def predict(self, X, coef: np.ndarray | None = None) -> np.ndarray:
        if coef is None:
            coef = self.coef_
        if coef is None:
            raise RuntimeError("fit 먼저 호출하세요.")
        return self._digitize(np.asarray(X, dtype=float), coef)

    @property
    def best_qwk(self) -> float | None:
        return None if self.result_ is None else float(-self.result_.fun)
