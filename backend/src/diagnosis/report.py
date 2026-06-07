"""진단/추천 레이어 — 예측 등급 → 사용자 진단 리포트.

주의: Prudential `Response`의 순서 방향(8이 표준체인지 최고위험인지)은
EDA로 확정해야 함(TECH_REVIEW §10.Q3). 기본값은 설정으로 뒤집을 수 있게 둠.
SHAP 설명은 인코딩에 민감하므로(§6) 인코딩 고정 후 사용.
"""
from __future__ import annotations

from dataclasses import dataclass, field


# 등급(1~8) → 리스크 티어 매핑 (방향성은 EDA 확정 후 조정)
# higher_is_better=True 가정: 8=우량/표준체, 1=고위험
RISK_TIER = {
    8: ("표준/우량체", "표준 보험료로 대부분 상품 가입 가능"),
    7: ("표준체", "표준 보험료, 일반 상품 가입 가능"),
    6: ("준표준체", "소폭 할증 가능, 대부분 상품 가입 가능"),
    5: ("경度 할증", "할증 보험료 적용 가능, 일부 특약 제한"),
    4: ("중등도 할증", "할증·보장 일부 제한 검토 필요"),
    3: ("고위험", "할증 또는 부담보 조건 가능성"),
    2: ("고위험", "인수 제한·부담보 조건 검토 필요"),
    1: ("최고위험", "표준 인수 곤란, 간편심사/유병자 상품 검토"),
}


@dataclass
class Diagnosis:
    grade: int
    tier: str
    guidance: str
    top_factors: list = field(default_factory=list)

    def to_text(self) -> str:
        lines = [
            f"■ 예측 언더라이팅 등급: {self.grade}/8 — {self.tier}",
            f"■ 가입 가이드: {self.guidance}",
        ]
        if self.top_factors:
            lines.append("■ 주요 영향 요인 (SHAP):")
            for name, val in self.top_factors:
                arrow = "▲" if val > 0 else "▼"
                lines.append(f"   - {name}: {arrow} ({val:+.3f})")
        lines.append("※ 본 진단은 참고용이며 실제 인수는 보험사 심사 규정을 따릅니다.")
        return "\n".join(lines)


def diagnose(grade: int, top_factors: list | None = None,
             higher_is_better: bool = True) -> Diagnosis:
    """등급 → 진단 객체. higher_is_better=False면 등급 방향을 뒤집어 해석."""
    key = grade if higher_is_better else (9 - grade)
    tier, guidance = RISK_TIER.get(key, ("미정", "등급 확인 필요"))
    return Diagnosis(grade=grade, tier=tier, guidance=guidance,
                     top_factors=top_factors or [])


def explain_with_shap(model, X_row, feature_names, top_k: int = 5):
    """단일 샘플 SHAP 상위 기여 피처 추출.

    주의(§6): SHAP 중요도는 인코딩에 민감 → 인코딩을 고정하고 해석할 것.
    """
    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)
    vals = shap_values[0] if hasattr(shap_values, "ndim") and shap_values.ndim > 1 else shap_values
    order = sorted(range(len(feature_names)), key=lambda i: abs(vals[i]), reverse=True)
    return [(feature_names[i], float(vals[i])) for i in order[:top_k]]
