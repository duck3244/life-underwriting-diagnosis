"""데모 앱 — 프로필 입력 → 언더라이팅 등급 진단.

실행: streamlit run app/streamlit_app.py
전제: train.py 로 학습된 아티팩트(models/)가 있어야 함.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.data.load import load_config
from src.diagnosis.report import diagnose
from predict import load_artifacts, predict_grades
from src.models.train import predict_ensemble

st.set_page_config(page_title="생명보험 언더라이팅 진단", layout="centered")
st.title("생명보험 언더라이팅 진단 데모")
st.caption("Prudential 기반 · 회귀+임계값(QWK) · 참고용")

CONFIG = load_config("configs/config.yaml")

if not Path(CONFIG["paths"]["model_dir"], "model.joblib").exists():
    st.warning("학습된 모델이 없습니다. 먼저 `python train.py` 를 실행하세요.")
    st.stop()

models, thresholds, pre, meta = load_artifacts(CONFIG)

st.subheader("프로필 입력 (CSV 업로드)")
uploaded = st.file_uploader("Prudential 형식 CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    id_col, target = CONFIG["data"]["id_col"], CONFIG["data"]["target"]
    X_raw = df.drop(columns=[c for c in (id_col, target) if c in df.columns])
    X = pre.transform(X_raw)
    grades = predict_grades(predict_ensemble(models, X, meta=meta), thresholds)

    idx = st.number_input("행 선택", 0, len(X) - 1, 0)
    d = diagnose(int(grades[idx]))
    st.metric("예측 언더라이팅 등급", f"{d.grade} / 8", d.tier)
    st.info(d.guidance)
    st.caption("※ 참고용. 실제 인수는 보험사 심사 규정을 따릅니다.")
