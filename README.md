# 생명보험 언더라이팅 진단 (Life Underwriting Diagnosis)

건강·인적 프로필 → **언더라이팅 리스크 등급(1~8) 예측** → 가입 적합성 진단/추천.
Kaggle **Prudential Life Insurance Assessment** 기반.

> **모노레포** — ML/API 백엔드(`backend/`) + 웹 프론트엔드(`frontend/`).

![생명보험 언더라이팅 진단 웹앱 — 단건 진단 화면](demo.png)

## 웹앱 기능
Vue 3 SPA가 3개 탭으로 구성된다(상세: [`frontend/README.md`](frontend/README.md)).
- **단건 진단** — 프로필 입력 → 등급(1~8)/티어/가이드 + 점수 위치 + SHAP 영향 요인.
- **배치 처리** — CSV 업로드 → 행별 등급 표·CSV 내보내기·등급 분포(+정답 동봉 시 QWK/혼동행렬).
- **모델 성능** — 저장된 OOF 지표(QWK/MAE/정확도) + 혼동행렬 히트맵.

## 구조
```
backend/    Python · ML 파이프라인 + FastAPI API (conda py311_pt)
frontend/   Vue 3 + Vite 5 + Tailwind 3 (Node 18 고정)
docs/ARCHITECTURE.md   시스템 아키텍처 (계층·데이터 흐름·배포, Mermaid)
docs/UML.md            UML 다이어그램 (클래스·시퀀스·컴포넌트·상태)
docs/TECH_REVIEW.md    기술 검토 (Part A: ML 모델 · Part B: 풀스택 웹 MVP)
```

## 핵심 설계 (ML)
- **모델**: GBDT(CatBoost/XGBoost) **회귀** + **임계값(7개) QWK 최대화** → 등급 매핑
- **결측**: 고결측 컬럼 드롭 + missing-indicator(SMIM) + null-count (native NaN)
- **임계값**: **OOF** 예측에 최적화(누수 방지) · **평가**: Quadratic Weighted Kappa
- 현재 OOF QWK **0.6645** (앙상블 + Ridge 스태킹). 상세: [`docs/TECH_REVIEW.md`](docs/TECH_REVIEW.md)

## 빠른 시작
```bash
# 1) 백엔드 API (터미널 1)
cd backend
conda activate py311_pt
pip install -r requirements.txt
python train.py --config configs/config.yaml   # (최초 1회) models/ 아티팩트 생성
uvicorn api.main:app --reload --port 8000       # http://localhost:8000/docs

# 2) 프론트엔드 (터미널 2)
cd frontend
nvm use            # Node 18.20.8 (.nvmrc)
npm install
npm run dev        # http://localhost:5173

# 백엔드 단위 테스트 (데이터 없이 가능)
cd backend && pytest -q
```

## 백엔드 CLI (backend/ 에서 실행)
```bash
python train.py --config configs/config.yaml     # 학습 + OOF QWK + 아티팩트 저장
python predict.py --input data/raw/test.csv --n 5 # 배치 추론 + 진단 리포트
streamlit run app/streamlit_app.py                # (선택) 데모 앱
```
> 주의: `configs/config.yaml` 의 경로(`models`, `reports`, `data/raw`)는 상대경로 →
> 백엔드 명령은 **`backend/` 디렉터리에서** 실행할 것.

## 주의
- `Response` 등급 방향(8=우량체 vs 최고위험)은 **EDA 확정 후** `diagnosis/report.py`의
  `higher_is_better` 조정. 진단 결과는 **참고용** — 실제 인수는 보험사 심사 규정을 따름.
