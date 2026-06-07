"""피처 엔지니어링 — TECH_REVIEW.md §10.Q1 결측 처리 전략 구현.

핵심:
- ~90%+ 결측 컬럼 드롭 (MH_10/24/32)
- 행별 null-count 피처 (결측 = 정보성 MNAR 신호)
- SMIM(Selective Missing Indicator): 카이제곱으로 정보성 결측만 mask 추가
- CatBoost native NaN 처리를 전제로 결측은 그대로 둠 (imputation 안 함)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.preprocessing import LabelEncoder

from src.features.engineer import add_engineered_features


class PrudentialPreprocessor:
    """fit/transform 패턴 전처리기. train에서 fit한 상태를 test에 동일 적용."""

    def __init__(self, config: dict):
        fcfg = config["features"]
        self.high_missing_cols: list[str] = list(fcfg.get("high_missing_cols", []))
        self.drop_threshold: float = float(fcfg.get("drop_missing_threshold", 0.9))
        self.add_null_count: bool = bool(fcfg.get("add_null_count", True))
        self.missing_indicator: str = fcfg.get("missing_indicator", "selective")
        self.smim_alpha: float = float(fcfg.get("smim_alpha", 0.01))
        self.engineer: bool = bool(fcfg.get("engineer", True))

        # fit 산출물
        self.dropped_cols_: list[str] = []
        self.indicator_cols_: list[str] = []
        self.cat_cols_: list[str] = []
        self.encoders_: dict[str, LabelEncoder] = {}
        self.feature_names_: list[str] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "PrudentialPreprocessor":
        X = X.copy()
        # null_count는 원본(FE 전) 결측 기준으로 산출 → 파생 NaN이 부풀리지 않도록
        self._null_count_cols = X.columns.tolist()
        if self.engineer:
            X = add_engineered_features(X)

        # 1) 고결측 컬럼 결정 (설정 + 임계값 초과). 실제 존재 컬럼만.
        miss_ratio = X.isna().mean()
        auto_drop = miss_ratio[miss_ratio > self.drop_threshold].index.tolist()
        configured = [c for c in self.high_missing_cols if c in X.columns]
        self.dropped_cols_ = sorted(set(configured) | set(auto_drop))

        # 2) SMIM: 정보성 결측 컬럼 선별 (드롭 대상 제외)
        candidates = [c for c in X.columns if c not in self.dropped_cols_ and X[c].isna().any()]
        if self.missing_indicator == "all":
            self.indicator_cols_ = candidates
        elif self.missing_indicator == "selective" and y is not None:
            self.indicator_cols_ = self._select_informative(X, y, candidates)
        else:
            self.indicator_cols_ = []

        # 3) 범주형(object) 컬럼 → LabelEncoder (Product_Info_2 등)
        work = X.drop(columns=self.dropped_cols_)
        self.cat_cols_ = work.select_dtypes(include=["object"]).columns.tolist()
        for c in self.cat_cols_:
            le = LabelEncoder()
            le.fit(work[c].astype(str).fillna("__nan__"))
            self.encoders_[c] = le

        # feature_names_ 확정을 위해 transform 한 번 수행
        self.feature_names_ = self.transform(X).columns.tolist()
        return self

    def _select_informative(self, X: pd.DataFrame, y: pd.Series, candidates: list[str]) -> list[str]:
        """카이제곱 검정으로 결측 여부(R_j)와 타깃(y) 독립성 검정 → 유의하면 채택."""
        selected = []
        y_arr = y.values
        for c in candidates:
            mask = X[c].isna().astype(int).values
            # 결측이 전부/전무면 검정 불가
            if mask.sum() == 0 or mask.sum() == len(mask):
                continue
            table = pd.crosstab(mask, y_arr)
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            try:
                _, p, _, _ = chi2_contingency(table)
            except ValueError:
                continue
            if p < self.smim_alpha:
                selected.append(c)
        return selected

    # ------------------------------------------------------------- transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # null-count (FE 전 원본 컬럼 기준)
        if self.add_null_count:
            base_cols = [c for c in getattr(self, "_null_count_cols", X.columns) if c in X.columns]
            null_count = X[base_cols].isna().sum(axis=1).astype(float)
        else:
            null_count = None

        # 파생 피처 (인코딩 전)
        if self.engineer:
            X = add_engineered_features(X)

        # missing indicator (mask) 추가
        indicators = {}
        for c in self.indicator_cols_:
            if c in X.columns:
                indicators[f"{c}__isna"] = X[c].isna().astype(int).values

        # 고결측 컬럼 드롭
        X = X.drop(columns=[c for c in self.dropped_cols_ if c in X.columns])

        # 범주형 인코딩
        for c in self.cat_cols_:
            if c in X.columns:
                le = self.encoders_[c]
                vals = X[c].astype(str).fillna("__nan__")
                # 미학습 라벨 → -1
                known = set(le.classes_)
                vals = vals.map(lambda v: v if v in known else "__nan__")
                if "__nan__" not in known:
                    vals = vals.replace("__nan__", le.classes_[0])
                X[c] = le.transform(vals)

        # 파생 피처 부착
        if null_count is not None:
            X["null_count"] = null_count.values
        for name, arr in indicators.items():
            X[name] = arr

        # CatBoost native NaN 처리를 위해 결측은 그대로 둠 (imputation 안 함)
        # 학습/추론 컬럼 정합성 보장
        if self.feature_names_:
            for col in self.feature_names_:
                if col not in X.columns:
                    X[col] = np.nan
            X = X[self.feature_names_]
        return X

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)
