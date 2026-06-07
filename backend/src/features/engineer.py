"""피처 엔지니어링 — Prudential 도메인 파생 변수 (QWK 개선용).

원본 스키마(인코딩 전)에서 동작. preprocess.transform 초반에 호출.
모두 결정적이라 train/test 정합성 보장.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

EPS = 1e-6

# Medical_Keyword_1..48 / Medical_History_1..41 패턴
_MK = re.compile(r"^Medical_Keyword_\d+$")
_MH = re.compile(r"^Medical_History_\d+$")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생 피처 추가 (원본 컬럼은 보존)."""
    df = df.copy()
    cols = set(df.columns)

    def has(*names):
        return all(n in cols for n in names)

    # 1) BMI·나이 상호작용 (언더라이팅 핵심 리스크 축)
    if has("BMI", "Ins_Age"):
        df["BMI_Age"] = df["BMI"] * df["Ins_Age"]
    if has("Ins_Age"):
        df["Age_sq"] = df["Ins_Age"] ** 2
    if has("BMI"):
        df["BMI_sq"] = df["BMI"] ** 2

    # 2) 체격 비율
    if has("Wt", "Ht"):
        df["Wt_Ht_ratio"] = df["Wt"] / (df["Ht"] + EPS)

    # 3) Medical_Keyword 합계 (보유 키워드 수 = 질병 부담 프록시)
    mk_cols = [c for c in df.columns if _MK.match(c)]
    if mk_cols:
        df["Med_Keyword_count"] = df[mk_cols].sum(axis=1)

    # 4) Medical_History 비결측 개수 (정보 충실도)
    mh_cols = [c for c in df.columns if _MH.match(c)]
    if mh_cols:
        df["Med_History_present"] = df[mh_cols].notna().sum(axis=1)

    # 5) Product_Info_2 분해 (문자+숫자 → 강한 피처, 알려진 트릭)
    if "Product_Info_2" in cols:
        pi2 = df["Product_Info_2"].astype(str)
        df["Product_Info_2_char"] = pi2.str[0]
        df["Product_Info_2_num"] = pd.to_numeric(pi2.str[1:], errors="coerce")

    return df


def engineered_feature_names() -> list[str]:
    """추가되는 파생 피처 이름(존재 시) — 참고용."""
    return [
        "BMI_Age", "Age_sq", "BMI_sq", "Wt_Ht_ratio",
        "Med_Keyword_count", "Med_History_present",
        "Product_Info_2_char", "Product_Info_2_num",
    ]
