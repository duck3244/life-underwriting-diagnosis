"""FastAPI 엔트리포인트.

실행 (backend/ 에서):
    conda activate py311_pt
    uvicorn api.main:app --reload --port 8000

전제: `python train.py` 로 models/ 아티팩트가 생성되어 있어야 진단이 동작한다.
모델이 없으면 /api/diagnose 는 503 을 반환한다(/api/health 로 상태 확인 가능).
"""
from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (BatchResponse, DiagnoseRequest, DiagnoseResponse,
                         HealthResponse, MetricsResponse, SchemaResponse)
from api.service import get_service

app = FastAPI(
    title="생명보험 언더라이팅 진단 API",
    description="Prudential 기반 회귀+임계값(QWK) 모델을 진단 API로 노출. 결과는 참고용.",
    version="0.1.0",
)

# 개발용 CORS — Vite dev 서버(5173). 운영에서는 실제 도메인으로 좁힐 것.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_ready=get_service().ready)


@app.get("/api/schema", response_model=SchemaResponse)
def schema() -> SchemaResponse:
    """프론트 폼 구성용 — 모델이 기대하는 원본 피처명 목록."""
    svc = get_service()
    if not svc.ready:
        raise HTTPException(503, "학습된 모델이 없습니다. backend에서 `python train.py` 실행 필요.")
    return SchemaResponse(
        feature_names=svc.feature_names,
        num_classes=int(svc.config["data"]["num_classes"]),
    )


@app.post("/api/diagnose", response_model=DiagnoseResponse)
def diagnose_endpoint(req: DiagnoseRequest) -> DiagnoseResponse:
    svc = get_service()
    if not svc.ready:
        raise HTTPException(503, "학습된 모델이 없습니다. backend에서 `python train.py` 실행 필요.")
    result = svc.diagnose_one(
        req.features, explain=req.explain, higher_is_better=req.higher_is_better,
    )
    return DiagnoseResponse(**result)


# 업로드 CSV 행 수 상한 — 메모리/응답 크기 보호 (필요 시 조정)
MAX_BATCH_ROWS = 10000


@app.post("/api/diagnose/batch", response_model=BatchResponse)
async def diagnose_batch_endpoint(
    file: UploadFile = File(..., description="Prudential 원본 스키마 CSV"),
    higher_is_better: bool = Query(default=True),
) -> BatchResponse:
    """CSV 업로드 → 행별 등급 + 요약 통계(+라벨 동봉 시 성능 지표).

    SHAP은 행별 비용이 커 배치에서는 제공하지 않는다(단건 진단에서 확인).
    """
    svc = get_service()
    if not svc.ready:
        raise HTTPException(503, "학습된 모델이 없습니다. backend에서 `python train.py` 실행 필요.")

    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # 파싱 실패 → 400
        raise HTTPException(400, f"CSV 파싱 실패: {e}")
    if df.empty:
        raise HTTPException(400, "빈 CSV 입니다.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(413, f"행 수 상한({MAX_BATCH_ROWS}) 초과: {len(df)}행")

    result = svc.diagnose_batch(df, higher_is_better=higher_is_better)
    return BatchResponse(**result)


@app.get("/api/metrics", response_model=MetricsResponse)
def metrics_endpoint() -> MetricsResponse:
    """학습 시 저장된 OOF 성능 지표(QWK/MAE/Acc/혼동행렬)."""
    svc = get_service()
    m = svc.stored_metrics()
    if m is None:
        raise HTTPException(404, "저장된 메트릭이 없습니다. backend에서 `python train.py` 실행 필요.")
    return MetricsResponse(**m)
