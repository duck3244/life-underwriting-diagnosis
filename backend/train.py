"""엔드투엔드 파이프라인 — 학습 + OOF 임계값 최적화 + 평가 + 아티팩트 저장.

실행:  python train.py --config configs/config.yaml
전제:  data/raw/train.csv (Kaggle Prudential)
환경:  conda activate py311_pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.load import load_config, load_raw, split_xy
from src.evaluation.metrics import report_metrics
from src.evaluation.thresholds import OptimizedRounder
from src.features.preprocess import PrudentialPreprocessor
from src.models.train import (fit_stacker, get_specs, save_artifacts,
                               train_full, train_oof)


def main(config_path: str):
    config = load_config(config_path)
    n_classes = config["data"]["num_classes"]

    print("[1/5] 데이터 로드")
    df = load_raw(config, split="train")
    X_raw, y, _ = split_xy(df, config)
    print(f"  shape={df.shape}, 타깃 분포:\n{y.value_counts().sort_index().to_string()}")

    print("[2/5] 전처리 (결측 처리 · null-count · SMIM)")
    pre = PrudentialPreprocessor(config)
    X = pre.fit_transform(X_raw, y)
    print(f"  드롭 컬럼: {pre.dropped_cols_}")
    print(f"  mask 추가({config['features']['missing_indicator']}): {len(pre.indicator_cols_)}개")
    print(f"  최종 피처 수: {X.shape[1]}")

    specs = get_specs(config)
    print(f"[3/5] OOF 회귀 예측 (누수 방지) — 멤버: {[s['type'] for s in specs]}")
    oof_pred, member_oof = train_oof(X, y, config)

    print("[4/5] 블렌딩 비교(단순평균 vs Ridge 스태킹) + 임계값 최적화")
    # 멤버별 단독 QWK(참고)
    if len(member_oof) > 1:
        for name, mo in member_oof.items():
            r = OptimizedRounder(n_classes=n_classes).fit(mo, y)
            print(f"    - {name:14s} 단독 QWK = {r.best_qwk_:.4f}")

    # 후보 1: 단순평균
    r_avg = OptimizedRounder(n_classes=n_classes).fit(oof_pred, y)
    qwk_avg = report_metrics(y, r_avg.predict(oof_pred))["qwk"]

    # 후보 2: Ridge 스태킹 (멤버>1일 때만)
    meta, qwk_stack, r_stack, stack_oof = None, -1.0, None, None
    if len(member_oof) > 1:
        meta, stack_oof = fit_stacker(member_oof, y, config)
        r_stack = OptimizedRounder(n_classes=n_classes).fit(stack_oof, y)
        qwk_stack = report_metrics(y, r_stack.predict(stack_oof))["qwk"]

    print(f"    · 단순평균  QWK = {qwk_avg:.4f}")
    if meta is not None:
        print(f"    · Ridge스택 QWK = {qwk_stack:.4f}  (weights={meta.coef_.round(3).tolist()})")

    # 더 나은 블렌드 선택
    if qwk_stack > qwk_avg:
        chosen_oof, rounder, use_meta = stack_oof, r_stack, meta
    else:
        chosen_oof, rounder, use_meta = oof_pred, r_avg, None

    metrics = report_metrics(y, rounder.predict(chosen_oof))
    print(f"  최적 임계값: {rounder.coef_.round(4).tolist()}")
    print(f"  [선택] OOF QWK = {metrics['qwk']:.4f} | MAE = {metrics['mae']:.4f} | Acc = {metrics['accuracy']:.4f}")

    print("[5/5] 전체 데이터로 최종 모델 학습 + 저장")
    models = train_full(X, y, config)
    save_artifacts(models, rounder.coef_, pre, config, meta=use_meta)

    # 리포트 저장
    reports = Path(config["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    with open(reports / "oof_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"  메트릭 저장 → {reports/'oof_metrics.json'}")
    print("완료.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
