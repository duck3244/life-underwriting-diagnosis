"""저장된 아티팩트로 단건/배치 예측 + 진단 리포트 생성.

실행: python predict.py --input data/raw/test.csv --n 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.load import load_config, split_xy
from src.diagnosis.report import diagnose, explain_with_shap
from src.models.train import predict_ensemble


def load_artifacts(config: dict):
    out = Path(config["paths"]["model_dir"])
    models = joblib.load(out / "model.joblib")   # list[Regressor]
    if not isinstance(models, list):
        models = [models]
    thresholds = np.load(out / "thresholds.npy")
    pre = joblib.load(out / "preprocessor.joblib")
    meta = joblib.load(out / "meta.joblib") if (out / "meta.joblib").exists() else None
    return models, thresholds, pre, meta


def predict_grades(reg_pred: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.digitize(reg_pred, np.sort(thresholds)) + 1


def main(input_path: str, config_path: str, n: int):
    config = load_config(config_path)
    models, thresholds, pre, meta = load_artifacts(config)

    df = pd.read_csv(input_path)
    X_raw, _, ids = split_xy(df, config)
    X = pre.transform(X_raw)

    reg = predict_ensemble(models, X, meta=meta)
    grades = predict_grades(reg, thresholds)

    for i in range(min(n, len(X))):
        try:
            # SHAP은 단일 트리모델 기준 — 앙상블 첫 멤버로 설명
            factors = explain_with_shap(models[0], X.iloc[[i]], list(X.columns))
        except Exception:
            factors = []
        d = diagnose(int(grades[i]), top_factors=factors)
        rid = ids.iloc[i] if ids is not None else i
        print(f"\n===== ID {rid} =====")
        print(d.to_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()
    main(args.input, args.config, args.n)
