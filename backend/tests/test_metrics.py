"""핵심 로직 단위 테스트 — 데이터 없이도 검증 가능."""
import numpy as np

from src.evaluation.metrics import quadratic_weighted_kappa, report_metrics
from src.evaluation.thresholds import OptimizedRounder


def test_qwk_perfect():
    y = [1, 2, 3, 4, 5, 6, 7, 8]
    assert quadratic_weighted_kappa(y, y) == 1.0


def test_qwk_penalizes_far_errors_more():
    y = [1, 2, 3, 4]
    near = [2, 3, 4, 3]   # 인접 오차
    far = [8, 8, 8, 8]    # 먼 오차
    assert quadratic_weighted_kappa(y, near) > quadratic_weighted_kappa(y, far)


def test_optimized_rounder_recovers_order():
    rng = np.random.default_rng(0)
    # 연속값이 등급과 단조 관계면 임계값 최적화로 높은 QWK 회복 가능해야
    y = rng.integers(1, 9, size=2000)
    x = y + rng.normal(0, 0.3, size=2000)  # 약한 노이즈
    rounder = OptimizedRounder(n_classes=8).fit(x, y)
    preds = rounder.predict(x)
    assert rounder.coef_.shape == (7,)              # 8등급 → 7경계
    assert quadratic_weighted_kappa(y, preds) > 0.9


def test_report_metrics_keys():
    m = report_metrics([1, 2, 3], [1, 2, 3])
    assert set(m) == {"qwk", "mae", "accuracy", "confusion_matrix"}
    assert m["mae"] == 0.0
