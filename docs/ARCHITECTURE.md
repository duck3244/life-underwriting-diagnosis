# 아키텍처 (Architecture) — 생명보험 언더라이팅 진단

> Prudential 기반 **회귀+임계값(QWK) ML 모델**을 학습/추론하고, 이를 **FastAPI**로 노출해
> **Vue 3 웹앱**에서 단건 진단·배치 처리·통계를 제공하는 모노레포.
> 관련 문서: [`TECH_REVIEW.md`](TECH_REVIEW.md) (기술 검토) · [`UML.md`](UML.md) (UML 다이어그램)
> 최종 갱신: 2026-06-07

---

## 1. 개요

| 구분 | 내용 |
|---|---|
| 도메인 | 건강·인적 프로필 → 언더라이팅 리스크 등급(1~8) 예측 + 가입 적합성 진단 |
| ML 접근 | GBDT 회귀(앙상블) + OOF 임계값(7개) QWK 최대화 → 등급 매핑 |
| 백엔드 | Python 3.11 (conda `py311_pt`) · ML 파이프라인 + FastAPI |
| 프론트 | Vue 3 + Vite 5 + Tailwind 3 (Node 18 고정) |
| 통신 | REST/JSON · dev: Vite proxy `/api`→`:8000` · 운영: CORS 화이트리스트 |
| 산출물 | `models/*.joblib`, `models/thresholds.npy`, `reports/oof_metrics.json` |

핵심 설계 원칙:
- **학습 1회, 추론 N회**: 무거운 학습은 CLI(`train.py`)로 오프라인 수행 → 아티팩트 저장.
  API는 아티팩트를 lazy 로드해 추론만 담당(ML 로직 재작성 0).
- **설정 주도(config-driven)**: `configs/config.yaml` 한 파일이 데이터·전처리·모델·CV·경로를 통제.
- **계층 분리**: data → features → models → evaluation → diagnosis, 그리고 그 위에 API/CLI 어댑터.
- **누수 방지**: 임계값은 반드시 OOF 예측에 최적화. 전처리기는 fit/transform 분리로 train→test 정합.

---

## 2. 시스템 컨텍스트 (C4 Level 1)

```mermaid
flowchart LR
    user(["사용자 / 언더라이터"])
    subgraph browser["브라우저 (Vue 3 SPA)"]
        spa["진단 웹앱<br/>단건 · 배치 · 통계"]
    end
    subgraph server["백엔드 (py311_pt)"]
        api["FastAPI<br/>/api/*"]
        artifacts[("아티팩트<br/>models/ · reports/")]
    end
    kaggle[("Kaggle Prudential<br/>train.csv / test.csv")]

    user --> spa
    spa -->|REST/JSON · /api| api
    api -->|lazy load| artifacts
    kaggle -.->|"오프라인 학습 (train.py)"| artifacts
```

- **온라인 경로**(실선): 사용자 → SPA → FastAPI → 아티팩트.
- **오프라인 경로**(점선): Kaggle 데이터로 `train.py` 실행 → 아티팩트 생성(배포 전 1회).

---

## 3. 컨테이너 / 모듈 구조 (C4 Level 2)

```mermaid
flowchart TB
    subgraph FE["frontend/ (Vue 3 · Vite 5 · Tailwind 3)"]
        main["main.js"] --> app["App.vue<br/>(탭 라우팅)"]
        app --> single["단건: 폼 + ShapBar + ThresholdLine"]
        app --> batch["배치: BatchPanel + GradeDistBar"]
        app --> metrics["성능: MetricsPanel + ConfusionMatrix"]
        app --> apijs["api.js (axios)"]
    end

    subgraph BE["backend/ (Python 3.11)"]
        subgraph APIL["api/ — HTTP 어댑터"]
            mainpy["main.py (엔드포인트)"]
            svc["service.py (DiagnosisService)"]
            sch["schemas.py (Pydantic)"]
        end
        subgraph CLI["CLI 진입점"]
            trainpy["train.py"]
            predictpy["predict.py"]
            tunepy["tune.py"]
        end
        subgraph CORE["src/ — ML 파이프라인"]
            data["data/load.py"]
            feat["features/<br/>preprocess · engineer"]
            mdl["models/train.py"]
            evaln["evaluation/<br/>thresholds · metrics"]
            diag["diagnosis/report.py"]
        end
        cfg["configs/config.yaml"]
        store[("models/ · reports/")]
    end

    apijs -->|"/api (proxy :8000)"| mainpy
    mainpy --> svc --> sch
    svc --> CORE
    trainpy --> CORE
    predictpy --> CORE
    CORE --> store
    svc -->|lazy load| store
    cfg -.->|설정 주입| CORE
    cfg -.-> svc
```

---

## 4. 백엔드 계층 아키텍처

ML 파이프라인은 단방향 의존(상위→하위)으로 구성된다. API/CLI는 최상위 어댑터다.

```mermaid
flowchart TB
    A["어댑터: api/ · CLI(train/predict/tune)"]
    B["diagnosis/report.py<br/>등급→티어/가이드, SHAP 설명"]
    C["evaluation/<br/>OptimizedRounder · QWK/metrics"]
    D["models/train.py<br/>앙상블 학습 · OOF · 스태킹 · 추론"]
    E["features/<br/>PrudentialPreprocessor · engineer"]
    F["data/load.py<br/>config · CSV · split_xy"]

    A --> B
    A --> C
    A --> D
    B --> C
    D --> E
    D --> F
    E --> F
    C --> F
```

| 계층 | 모듈 | 책임 | 핵심 심볼 |
|---|---|---|---|
| Data | `src/data/load.py` | 설정·원본 CSV 로드, X/y/ID 분리 | `load_config`, `load_raw`, `split_xy` |
| Features | `src/features/preprocess.py` | 결측 처리·SMIM·null-count·인코딩 (fit/transform) | `PrudentialPreprocessor` |
| Features | `src/features/engineer.py` | 도메인 파생 피처 | `add_engineered_features` |
| Models | `src/models/train.py` | 앙상블 학습·OOF·Ridge 스태킹·추론·저장 | `train_oof`, `train_full`, `fit_stacker`, `predict_ensemble`, `save_artifacts` |
| Evaluation | `src/evaluation/thresholds.py` | 회귀값→등급 임계값 QWK 최적화 | `OptimizedRounder` |
| Evaluation | `src/evaluation/metrics.py` | QWK·MAE·정확도·혼동행렬 | `quadratic_weighted_kappa`, `report_metrics` |
| Diagnosis | `src/diagnosis/report.py` | 등급→리스크 티어/가이드, SHAP 상위 요인 | `diagnose`, `Diagnosis`, `explain_with_shap` |
| API | `api/service.py` | 아티팩트 lazy 로드 + 단건/배치 추론 + 저장 메트릭 | `DiagnosisService` |
| API | `api/main.py` | FastAPI 엔드포인트, 입력 검증, 에러 매핑 | `health/schema/diagnose/diagnose_batch/metrics` |
| API | `api/schemas.py` | 요청/응답 Pydantic 모델 | `DiagnoseRequest`, `BatchResponse`, … |

---

## 5. 데이터 흐름

### 5.1 학습 파이프라인 (오프라인, `train.py`)

```mermaid
flowchart LR
    csv["train.csv"] --> sx["split_xy"]
    sx --> pre["PrudentialPreprocessor<br/>.fit_transform"]
    pre --> oof["train_oof<br/>(StratifiedKFold 멤버 OOF)"]
    oof --> blend{"블렌드 선택<br/>단순평균 vs Ridge 스태킹"}
    blend --> round["OptimizedRounder.fit<br/>(OOF에 임계값 QWK 최적화)"]
    round --> full["train_full<br/>(전체 데이터 재학습)"]
    full --> save["save_artifacts"]
    round --> save
    pre --> save
    blend -.->|meta| save
    save --> store[("models/ · reports/oof_metrics.json")]
```

핵심: **임계값은 OOF 예측에 fit**(누수 방지) → 최종 모델은 전체 데이터로 재학습. 둘은 분리된 산출물.

### 5.2 단건 진단 (온라인, `POST /api/diagnose`)

```mermaid
sequenceDiagram
    participant FE as App.vue
    participant API as main.py
    participant SVC as DiagnosisService
    participant ML as preprocess/train/diagnosis

    FE->>API: POST /api/diagnose {features, explain}
    API->>SVC: diagnose_one(...)
    SVC->>SVC: load() (최초 1회, lru_cache)
    SVC->>ML: pre.transform(1행)
    SVC->>ML: predict_ensemble → predict_grades
    alt explain=true
        SVC->>ML: explain_with_shap (단건)
    end
    SVC->>ML: diagnose(grade) → tier/guidance
    SVC-->>API: {grade, tier, guidance, score, thresholds, top_factors}
    API-->>FE: DiagnoseResponse(JSON)
```

### 5.3 배치 처리 (온라인, `POST /api/diagnose/batch`)

업로드 CSV 전체를 **벡터화 1회 추론**(행별 루프 아님). 정답(`Response`) 컬럼이 있으면 성능 지표도 산출.

```mermaid
flowchart LR
    up["CSV 업로드"] --> guard{"검증<br/>파싱/빈파일/행수≤10000"}
    guard -->|OK| sx["split_xy → X, y?, ids"]
    sx --> tf["pre.transform(전체)"]
    tf --> pe["predict_ensemble → predict_grades"]
    pe --> rows["행별 등급/티어/점수"]
    pe --> summ["요약: 등급분포·티어·점수통계"]
    sx -->|y 존재| met["report_metrics(QWK/혼동행렬)"]
    rows --> resp["BatchResponse"]
    summ --> resp
    met --> resp
    guard -->|실패| err["400 / 413"]
```

### 5.4 통계 (모델 성능, `GET /api/metrics`)

학습 시 저장된 `reports/oof_metrics.json`(QWK/MAE/Acc/혼동행렬)을 읽어 그대로 반환 → 프론트가 카드 + `ConfusionMatrix` 히트맵으로 렌더.

---

## 6. API 표면

| 메서드 | 경로 | 요청 | 응답 | 비고 |
|---|---|---|---|---|
| GET | `/api/health` | — | `{status, model_ready}` | 항상 200 |
| GET | `/api/schema` | — | `{feature_names, num_classes}` | 폼 구성용, 미학습 503 |
| POST | `/api/diagnose` | `DiagnoseRequest` | `DiagnoseResponse` | SHAP 옵션, 미학습 503 |
| POST | `/api/diagnose/batch` | `multipart/form-data` (CSV) | `BatchResponse` | 파싱 400·행수초과 413·미학습 503 |
| GET | `/api/metrics` | — | `MetricsResponse` | 저장 메트릭 없으면 404 |
| GET | `/docs`, `/openapi.json` | — | Swagger UI | FastAPI 자동 |

오류 정책: 모델 아티팩트 부재 시 추론/스키마 계열은 **503**(가이드 메시지 포함), `health`만 200.

---

## 7. 프론트엔드 구조

```mermaid
flowchart TB
    main["main.js → createApp(App)"] --> app["App.vue"]
    app -->|tab=single| form["입력 폼"]
    form --> shap["ShapBar.vue (Chart.js)"]
    form --> thr["ThresholdLine.vue (SVG)"]
    app -->|tab=batch| bp["BatchPanel.vue"]
    bp --> gd["GradeDistBar.vue (Chart.js)"]
    bp --> cm1["ConfusionMatrix.vue"]
    app -->|tab=metrics| mp["MetricsPanel.vue"]
    mp --> cm2["ConfusionMatrix.vue"]
    app --> api["api.js (axios, baseURL=/api)"]
    bp --> api
    mp --> api
```

- **상태**: 컴포넌트 로컬 상태(`ref`/`reactive`)만 사용 — 전역 스토어(Pinia) 미도입(MVP 단순성).
- **시각화**: Chart.js(막대) + 무의존 SVG/CSS(임계값 선·혼동행렬)로 번들 최소화.
- **API 계약**: `api.js`가 단일 axios 인스턴스. 배치는 `FormData`로 CSV 전송.

---

## 8. 기술 스택 & 제약

| 영역 | 채택 | 제약/이유 |
|---|---|---|
| 백엔드 런타임 | Python 3.11 (`py311_pt`) | 기존 ML 코드/환경 재사용 |
| API | FastAPI + Uvicorn + Pydantic v2 | async, 자동 OpenAPI, 추론 코드 어댑팅 |
| 파일 업로드 | python-multipart | 배치 CSV(UploadFile) |
| ML | CatBoost · XGBoost · HistGBM · scikit-learn · scipy · SHAP | NaN-native GBDT 앙상블 + 임계값 최적화 |
| 직렬화 | joblib(.joblib) · numpy(.npy) · json | 모델/전처리기/임계값/메트릭 |
| 프론트 | Vue 3.5 · Vite 5.4 · Tailwind 3.4 · Chart.js 4.5 | **Node 18 고정** — 최신 메이저는 Node 20+ 요구 |

> ⚠️ **Node 18 고정이 프론트 스택 선택의 지배 변수**다. 버전 매트릭스는 [`TECH_REVIEW.md`](TECH_REVIEW.md) Part B §B2 참조.

---

## 9. 배포 토폴로지

```mermaid
flowchart LR
    subgraph dev["개발"]
        v["Vite dev :5173"] -->|proxy /api| u["uvicorn --reload :8000"]
    end
    subgraph prod["운영 (예시)"]
        cdn["정적 빌드 dist/<br/>Nginx/CDN 또는 FastAPI StaticFiles"]
        gunicorn["gunicorn + uvicorn worker<br/>(CORS 화이트리스트)"]
        cdn -->|XHR| gunicorn
        gunicorn --> art[("models/ · reports/")]
    end
```

- **개발**: 프록시로 동일 출처 → CORS 불필요.
- **운영**: 정적 빌드 서빙 + API 워커. 교차 출처 시 `CORSMiddleware` 도메인 화이트리스트 교체.
  워커별 모델 메모리 복제 주의, 첫 요청 콜드스타트는 warm-up 호출 권장.

---

## 10. 횡단 관심사 (Cross-cutting)

| 관심사 | 처리 |
|---|---|
| 설정 | `configs/config.yaml` 단일 소스, `load_config`로 주입. 경로는 **CWD 기준 상대** → 백엔드 명령은 `backend/`에서 실행 |
| 모델 수명주기 | lazy 싱글톤(`functools.lru_cache` + `_loaded` 플래그) — 프로세스당 1회 로드 |
| 재현성 | 모든 난수 `random_seed=42`, `package-lock.json`/`requirements.txt` 핀 고정 |
| 누수 방지 | OOF 임계값 학습, `cross_val_predict` 스태킹 |
| 입력 견고성 | 부분 입력 허용(누락=NaN, GBDT native), 미학습 라벨→`__nan__`, 배치 가드(400/413) |
| 오류 처리 | 미학습 503, SHAP 예외 시 빈 배열 폴백 |
| 안전 고지 | 진단은 "참고용", 등급 방향(`higher_is_better`) EDA 확정 전까지 가정값 |

---

## 11. 디렉터리 맵

```
life-underwriting-diagnosis/
├── backend/
│   ├── api/              main.py · service.py · schemas.py   # HTTP 어댑터
│   ├── src/
│   │   ├── data/         load.py
│   │   ├── features/     preprocess.py · engineer.py
│   │   ├── models/       train.py
│   │   ├── evaluation/   thresholds.py · metrics.py
│   │   └── diagnosis/    report.py
│   ├── train.py predict.py tune.py     # CLI 진입점
│   ├── configs/config.yaml             # 단일 설정 소스
│   ├── models/  reports/               # 산출물(아티팩트/메트릭)
│   └── tests/                          # pytest
├── frontend/
│   └── src/  main.js · App.vue · api.js · components/   # Vue SPA
└── docs/  ARCHITECTURE.md · UML.md · TECH_REVIEW.md
```
