"""진단 서비스 — 저장된 아티팩트 로드 + 단건 추론 + 진단 리포트.

기존 학습/추론 코드(predict.py, src/*)를 재사용해 HTTP 레이어와 ML 로직을 분리한다.
아티팩트는 최초 요청 시 1회 로드(lazy)하여 프로세스 수명 동안 재사용한다.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from predict import load_artifacts, predict_grades
from src.data.load import load_config, split_xy
from src.diagnosis.report import diagnose, explain_with_shap
from src.evaluation.metrics import report_metrics
from src.models.train import predict_ensemble

CONFIG_PATH = "configs/config.yaml"


class DiagnosisService:
    def __init__(self, config_path: str = CONFIG_PATH):
        self.config = load_config(config_path)
        self.models = self.thresholds = self.pre = self.meta = None
        self._loaded = False

    @property
    def ready(self) -> bool:
        """학습 아티팩트 존재 여부."""
        model_path = Path(self.config["paths"]["model_dir"]) / "model.joblib"
        return model_path.exists()

    def load(self) -> None:
        if self._loaded:
            return
        self.models, self.thresholds, self.pre, self.meta = load_artifacts(self.config)
        self._loaded = True

    @property
    def feature_names(self) -> list[str]:
        """모델이 기대하는 원본(전처리 전) 피처명 목록 — 폼 구성용."""
        self.load()
        return list(getattr(self.pre, "_null_count_cols", []) or [])

    def _raw_row(self, features: dict) -> pd.DataFrame:
        """부분 입력 dict → 전체 폭 원본 1행 DataFrame(누락=NaN)."""
        cols = self.feature_names
        if cols:
            row = {c: features.get(c, np.nan) for c in cols}
            # 모델이 모르는 추가 키도 전달(전처리기가 정합 처리)
            for k, v in features.items():
                row.setdefault(k, v)
        else:
            row = dict(features)
        return pd.DataFrame([row])

    def diagnose_one(self, features: dict, explain: bool = False,
                     higher_is_better: bool = True) -> dict:
        self.load()
        X = self.pre.transform(self._raw_row(features))
        reg = predict_ensemble(self.models, X, meta=self.meta)
        grade = int(predict_grades(reg, self.thresholds)[0])

        factors: list = []
        if explain:
            try:
                # SHAP은 앙상블 첫 멤버(트리모델) 기준
                factors = explain_with_shap(self.models[0], X.iloc[[0]], list(X.columns))
            except Exception:
                factors = []

        d = diagnose(grade, top_factors=factors, higher_is_better=higher_is_better)
        return {
            "grade": d.grade,
            "tier": d.tier,
            "guidance": d.guidance,
            "score": float(reg[0]),
            "thresholds": [float(t) for t in np.sort(self.thresholds)],
            "top_factors": [{"name": n, "value": float(v)} for n, v in d.top_factors],
        }

    def diagnose_batch(self, df: pd.DataFrame, higher_is_better: bool = True) -> dict:
        """CSV 한 파일(여러 행) → 행별 등급 + 요약 통계.

        기존 벡터화 추론 경로(predict.py main과 동일)를 재사용한다 — 행별 루프 없음.
        타깃(Response) 컬럼이 포함된 경우 배치 성능 지표(QWK 등)도 함께 계산한다.
        SHAP은 행별 비용이 커 배치에서는 제공하지 않는다.
        """
        self.load()
        X_raw, y, ids = split_xy(df, self.config)
        X = self.pre.transform(X_raw)
        reg = predict_ensemble(self.models, X, meta=self.meta)
        grades = predict_grades(reg, self.thresholds)

        rows = []
        for i in range(len(grades)):
            grade = int(grades[i])
            d = diagnose(grade, higher_is_better=higher_is_better)
            rows.append({
                "id": (int(ids.iloc[i]) if ids is not None else i),
                "grade": grade,
                "tier": d.tier,
                "score": float(reg[i]),
            })

        num_classes = int(self.config["data"]["num_classes"])
        grade_counts = {g: 0 for g in range(1, num_classes + 1)}
        tier_counts: dict[str, int] = {}
        for r in rows:
            grade_counts[r["grade"]] = grade_counts.get(r["grade"], 0) + 1
            tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1

        summary = {
            "count": len(rows),
            "score_mean": float(np.mean(reg)) if len(reg) else 0.0,
            "score_min": float(np.min(reg)) if len(reg) else 0.0,
            "score_max": float(np.max(reg)) if len(reg) else 0.0,
            "grade_distribution": [
                {"grade": g, "count": grade_counts[g]}
                for g in range(1, num_classes + 1)
            ],
            "tier_distribution": [
                {"tier": t, "count": c} for t, c in tier_counts.items()
            ],
        }

        # 정답 라벨이 동봉된 경우에만 배치 성능 지표 산출
        batch_metrics = None
        if y is not None:
            batch_metrics = report_metrics(y.to_numpy(), grades)

        return {"rows": rows, "summary": summary, "metrics": batch_metrics}

    def stored_metrics(self) -> dict | None:
        """학습 시 저장된 OOF 성능 지표(reports/oof_metrics.json)."""
        path = Path(self.config["paths"]["reports_dir"]) / "oof_metrics.json"
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


@lru_cache
def get_service() -> DiagnosisService:
    """프로세스 단일 인스턴스."""
    return DiagnosisService()
