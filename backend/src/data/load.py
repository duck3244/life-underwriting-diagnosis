"""데이터 로딩 — Kaggle Prudential Life Insurance Assessment."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """YAML 설정 로드."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_raw(config: dict, split: str = "train") -> pd.DataFrame:
    """원본 CSV 로드.

    Parameters
    ----------
    split : "train" | "test"
    """
    data_cfg = config["data"]
    fname = data_cfg["train_file"] if split == "train" else data_cfg["test_file"]
    fpath = Path(data_cfg["raw_dir"]) / fname
    if not fpath.exists():
        raise FileNotFoundError(
            f"{fpath} 가 없습니다. Kaggle Prudential 데이터를 data/raw/ 에 두세요.\n"
            "  https://www.kaggle.com/c/prudential-life-insurance-assessment/data"
        )
    return pd.read_csv(fpath)


def split_xy(df: pd.DataFrame, config: dict):
    """특징/타깃/ID 분리. 타깃이 없으면(테스트셋) y=None."""
    id_col = config["data"]["id_col"]
    target = config["data"]["target"]
    ids = df[id_col] if id_col in df.columns else None
    y = df[target] if target in df.columns else None
    drop_cols = [c for c in (id_col, target) if c in df.columns]
    X = df.drop(columns=drop_cols)
    return X, y, ids
