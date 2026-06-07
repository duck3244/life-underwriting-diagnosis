"""API 요청/응답 스키마 (Pydantic v2)."""
from __future__ import annotations

from typing import Union

from pydantic import BaseModel, Field

# Prudential 피처 값: 수치형 또는 범주형(Product_Info_2 등 문자열) 허용. 결측은 None.
FeatureValue = Union[float, int, str, None]


class DiagnoseRequest(BaseModel):
    """단건 진단 요청.

    features: Prudential 원본 피처명 → 값. 일부만 채워도 됨
              (누락 피처는 NaN 처리 → GBDT native 결측 처리).
    """
    features: dict[str, FeatureValue] = Field(default_factory=dict)
    explain: bool = Field(default=False, description="SHAP 상위 기여 요인 포함 여부")
    higher_is_better: bool = Field(
        default=True, description="등급 방향(8=우량체 가정). EDA 확정 후 조정",
    )


class Factor(BaseModel):
    name: str
    value: float


class DiagnoseResponse(BaseModel):
    grade: int = Field(description="예측 언더라이팅 등급 1~8")
    tier: str = Field(description="리스크 티어 레이블")
    guidance: str = Field(description="가입 가이드")
    score: float = Field(description="회귀 연속 예측값(임계값 매핑 전)")
    thresholds: list[float] = Field(
        default_factory=list,
        description="등급 경계 7개(오름차순). score 위치 도식화용",
    )
    top_factors: list[Factor] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    model_ready: bool


class SchemaResponse(BaseModel):
    """프론트엔드 폼 구성용 — 모델이 기대하는 원본 피처명 목록."""
    feature_names: list[str]
    num_classes: int


class BatchRow(BaseModel):
    id: int
    grade: int
    tier: str
    score: float


class GradeCount(BaseModel):
    grade: int
    count: int


class TierCount(BaseModel):
    tier: str
    count: int


class BatchSummary(BaseModel):
    count: int
    score_mean: float
    score_min: float
    score_max: float
    grade_distribution: list[GradeCount] = Field(default_factory=list)
    tier_distribution: list[TierCount] = Field(default_factory=list)


class MetricsResponse(BaseModel):
    """모델 성능 지표 — 배치(라벨 동봉 시) 또는 저장된 OOF 지표."""
    qwk: float
    mae: float
    accuracy: float
    confusion_matrix: list[list[int]] = Field(default_factory=list)


class BatchResponse(BaseModel):
    rows: list[BatchRow] = Field(default_factory=list)
    summary: BatchSummary
    metrics: MetricsResponse | None = Field(
        default=None, description="정답(Response) 컬럼 동봉 시에만 산출",
    )
