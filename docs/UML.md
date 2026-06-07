# UML — 생명보험 언더라이팅 진단

> 프로젝트의 구조/행위를 UML(클래스·시퀀스·컴포넌트·상태·활동) 다이어그램으로 정리.
> 다이어그램은 Mermaid. 시스템 전반 설명은 [`ARCHITECTURE.md`](ARCHITECTURE.md), 기술 근거는 [`TECH_REVIEW.md`](TECH_REVIEW.md) 참조.
> 최종 갱신: 2026-06-07

> 표기 메모: Python 모듈의 자유 함수(클래스 미소속)는 편의상 `<<module>>` 스테레오타입의
> 의사-클래스로 묶어 표현했다. 실제 코드에서는 모듈 레벨 함수다.

---

## 1. 클래스 다이어그램 — ML 코어 (`src/`)

```mermaid
classDiagram
    class PrudentialPreprocessor {
        +high_missing_cols: list~str~
        +drop_threshold: float
        +add_null_count: bool
        +missing_indicator: str
        +smim_alpha: float
        +engineer: bool
        +dropped_cols_: list~str~
        +indicator_cols_: list~str~
        +cat_cols_: list~str~
        +encoders_: dict
        +feature_names_: list~str~
        +__init__(config: dict)
        +fit(X, y) PrudentialPreprocessor
        +transform(X) DataFrame
        +fit_transform(X, y) DataFrame
        -_select_informative(X, y, candidates) list~str~
    }

    class OptimizedRounder {
        +n_classes: int
        +method: str
        +n_restarts: int
        +seed: int
        +coef_: ndarray
        +best_qwk_: float
        +fit(X, y, initial_coef) OptimizedRounder
        +predict(X, coef) ndarray
        -_digitize(X, coef) ndarray
        -_loss(coef, X, y) float
    }

    class Diagnosis {
        +grade: int
        +tier: str
        +guidance: str
        +top_factors: list
        +to_text() str
    }

    class ModelTraining {
        <<module: models/train.py>>
        +train_oof(X, y, config) tuple
        +train_full(X, y, config) list
        +fit_stacker(member_oof, y, config) tuple
        +predict_ensemble(models, X, meta) ndarray
        +save_artifacts(models, thresholds, pre, config, meta)
        +get_specs(config) list~dict~
        -_make_one(spec, config, valid) Regressor
        -_fit(model, X_tr, y_tr, X_val, y_val) Regressor
    }

    class Featurize {
        <<module: features/engineer.py>>
        +add_engineered_features(df) DataFrame
        +engineered_feature_names() list~str~
    }

    class DataLoad {
        <<module: data/load.py>>
        +load_config(path) dict
        +load_raw(config, split) DataFrame
        +split_xy(df, config) tuple
    }

    class Metrics {
        <<module: evaluation/metrics.py>>
        +quadratic_weighted_kappa(y_true, y_pred) float
        +report_metrics(y_true, y_pred) dict
    }

    class Report {
        <<module: diagnosis/report.py>>
        +RISK_TIER: dict
        +diagnose(grade, top_factors, higher_is_better) Diagnosis
        +explain_with_shap(model, X_row, names, top_k) list
    }

    PrudentialPreprocessor ..> Featurize : uses
    OptimizedRounder ..> Metrics : QWK loss
    ModelTraining ..> DataLoad : config
    Report ..> Diagnosis : creates
    PrudentialPreprocessor o-- LabelEncoder : encoders_
```

---

## 2. 클래스 다이어그램 — API 레이어 (`api/`)

```mermaid
classDiagram
    class DiagnosisService {
        +config: dict
        +models: list
        +thresholds: ndarray
        +pre: PrudentialPreprocessor
        +meta: Ridge
        -_loaded: bool
        +ready: bool
        +feature_names: list~str~
        +__init__(config_path)
        +load() void
        +diagnose_one(features, explain, higher_is_better) dict
        +diagnose_batch(df, higher_is_better) dict
        +stored_metrics() dict
        -_raw_row(features) DataFrame
    }

    class FastAPIApp {
        <<module: api/main.py>>
        +health() HealthResponse
        +schema() SchemaResponse
        +diagnose_endpoint(req) DiagnoseResponse
        +diagnose_batch_endpoint(file, higher_is_better) BatchResponse
        +metrics_endpoint() MetricsResponse
        +get_service() DiagnosisService
    }

    class DiagnoseRequest {
        +features: dict
        +explain: bool
        +higher_is_better: bool
    }
    class DiagnoseResponse {
        +grade: int
        +tier: str
        +guidance: str
        +score: float
        +thresholds: list~float~
        +top_factors: list~Factor~
    }
    class BatchResponse {
        +rows: list~BatchRow~
        +summary: BatchSummary
        +metrics: MetricsResponse
    }
    class BatchRow {
        +id: int
        +grade: int
        +tier: str
        +score: float
    }
    class BatchSummary {
        +count: int
        +score_mean: float
        +score_min: float
        +score_max: float
        +grade_distribution: list~GradeCount~
        +tier_distribution: list~TierCount~
    }
    class MetricsResponse {
        +qwk: float
        +mae: float
        +accuracy: float
        +confusion_matrix: list
    }
    class HealthResponse {
        +status: str
        +model_ready: bool
    }
    class SchemaResponse {
        +feature_names: list~str~
        +num_classes: int
    }

    FastAPIApp ..> DiagnosisService : get_service()
    FastAPIApp ..> DiagnoseRequest
    FastAPIApp ..> DiagnoseResponse
    FastAPIApp ..> BatchResponse
    FastAPIApp ..> MetricsResponse
    FastAPIApp ..> HealthResponse
    FastAPIApp ..> SchemaResponse
    DiagnosisService ..> PrudentialPreprocessor : uses
    DiagnosisService ..> ModelTraining : predict_ensemble
    DiagnosisService ..> Report : diagnose/explain
    BatchResponse o-- BatchRow
    BatchResponse o-- BatchSummary
    BatchResponse o-- MetricsResponse
```

> Pydantic 모델(`DiagnoseRequest` 등)은 모두 `BaseModel` 상속. `Factor`, `GradeCount`, `TierCount`는
> 각각 `{name,value}`, `{grade,count}`, `{tier,count}` 형태의 단순 값 객체.

---

## 3. 시퀀스 다이어그램 — 학습 파이프라인 (`python train.py`)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 개발자(CLI)
    participant T as train.py
    participant L as data/load
    participant P as PrudentialPreprocessor
    participant M as models/train
    participant R as OptimizedRounder
    participant E as evaluation/metrics
    participant FS as 파일시스템

    Dev->>T: python train.py --config ...
    T->>L: load_config / load_raw / split_xy
    L-->>T: X_raw, y
    T->>P: fit_transform(X_raw, y)
    P-->>T: X (engineered + SMIM + null_count)
    T->>M: train_oof(X, y, config)
    M-->>T: oof_pred, member_oof
    T->>R: fit(oof_pred, y) [단순평균 후보]
    alt 멤버 > 1
        T->>M: fit_stacker(member_oof, y)
        M-->>T: meta(Ridge), stack_oof
        T->>R: fit(stack_oof, y) [스태킹 후보]
    end
    T->>E: report_metrics(y, chosen)
    E-->>T: {qwk, mae, accuracy, cm}
    Note over T: 더 높은 QWK 블렌드 선택
    T->>M: train_full(X, y) [전체 재학습]
    M-->>T: models
    T->>M: save_artifacts(models, thresholds, pre, meta)
    M->>FS: model/thresholds/preprocessor/meta.joblib
    T->>FS: reports/oof_metrics.json
```

---

## 4. 시퀀스 다이어그램 — 단건 진단 (`POST /api/diagnose`)

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant FE as App.vue / api.js
    participant API as main.py
    participant SVC as DiagnosisService
    participant P as Preprocessor
    participant M as predict_ensemble
    participant D as report.diagnose

    U->>FE: 폼 제출
    FE->>API: POST /api/diagnose {features, explain}
    API->>SVC: get_service().diagnose_one(...)
    alt 미학습(ready=false)
        API-->>FE: 503 (가이드 메시지)
    else 정상
        SVC->>SVC: load() (lru_cache, 최초 1회)
        SVC->>P: transform(_raw_row(features))
        P-->>SVC: X (1행)
        SVC->>M: predict_ensemble(models, X, meta)
        M-->>SVC: reg(연속 점수)
        SVC->>SVC: predict_grades(reg, thresholds)
        opt explain=true
            SVC->>P: explain_with_shap(models[0], X)
        end
        SVC->>D: diagnose(grade, factors, higher_is_better)
        D-->>SVC: Diagnosis(tier, guidance)
        SVC-->>API: dict(grade, tier, score, thresholds, top_factors)
        API-->>FE: DiagnoseResponse(JSON)
        FE->>U: 등급/티어 + ThresholdLine + ShapBar
    end
```

---

## 5. 시퀀스 다이어그램 — 배치 처리 (`POST /api/diagnose/batch`)

```mermaid
sequenceDiagram
    autonumber
    actor U as 사용자
    participant FE as BatchPanel.vue
    participant API as main.py
    participant SVC as DiagnosisService
    participant ML as Preprocessor/Ensemble
    participant E as report_metrics

    U->>FE: CSV 선택 + 실행
    FE->>API: POST /api/diagnose/batch (multipart CSV)
    API->>API: pd.read_csv(BytesIO)
    alt 파싱 실패 / 빈 파일 / 행수>10000
        API-->>FE: 400 / 413
    else 정상
        API->>SVC: diagnose_batch(df, higher_is_better)
        SVC->>ML: split_xy → transform → predict_ensemble → predict_grades
        ML-->>SVC: grades, reg
        SVC->>SVC: 행별 diagnose + 요약 통계 집계
        opt Response 컬럼 존재
            SVC->>E: report_metrics(y, grades)
            E-->>SVC: {qwk, mae, acc, cm}
        end
        SVC-->>API: {rows, summary, metrics?}
        API-->>FE: BatchResponse(JSON)
        FE->>U: 표 + GradeDistBar + (ConfusionMatrix)
    end
```

---

## 6. 컴포넌트 다이어그램 — 프론트엔드

```mermaid
flowchart TB
    main["main.js"] --> App["App.vue<br/>«탭 컨테이너»"]

    subgraph single["탭: 단건 진단"]
        Form["입력 폼 (App.vue 내부)"]
        ShapBar["ShapBar.vue<br/>«Chart.js Bar»"]
        ThresholdLine["ThresholdLine.vue<br/>«SVG»"]
    end
    subgraph batch["탭: 배치 처리"]
        BatchPanel["BatchPanel.vue"]
        GradeDistBar["GradeDistBar.vue<br/>«Chart.js Bar»"]
        CM1["ConfusionMatrix.vue<br/>«CSS heatmap»"]
    end
    subgraph metrics["탭: 모델 성능"]
        MetricsPanel["MetricsPanel.vue"]
        CM2["ConfusionMatrix.vue"]
    end

    App --> Form --> ShapBar
    Form --> ThresholdLine
    App --> BatchPanel --> GradeDistBar
    BatchPanel --> CM1
    App --> MetricsPanel --> CM2

    api["api.js «axios»"]
    Form -->|diagnose| api
    BatchPanel -->|diagnoseBatch| api
    MetricsPanel -->|getMetrics| api
    api -->|"/api (proxy)"| backend(["FastAPI :8000"])
```

---

## 7. 상태 다이어그램 — DiagnosisService 모델 로딩

```mermaid
stateDiagram-v2
    [*] --> Constructed: __init__(config)
    Constructed --> NotReady: ready? (model.joblib 없음)
    Constructed --> Ready: ready? (아티팩트 존재)
    NotReady --> NotReady: 추론 요청 → 503
    NotReady --> Ready: train.py 실행 후 재기동
    Ready --> Loaded: 최초 추론 시 load()
    Loaded --> Loaded: 이후 요청 (lru_cache 재사용)
    Loaded --> [*]: 프로세스 종료
```

---

## 8. 활동 다이어그램 — 회귀+임계값 등급 결정

```mermaid
flowchart TD
    start([연속 회귀 점수 reg]) --> sort["임계값 7개 정렬 (np.sort)"]
    sort --> dig["np.digitize(reg, bins) + 1"]
    dig --> grade{"등급 1~8"}
    grade --> tier["RISK_TIER 매핑<br/>higher_is_better 방향 반영"]
    tier --> out(["Diagnosis: tier + guidance"])
```

> 임계값은 학습 시 `OptimizedRounder`가 OOF 예측에 대해 QWK를 최대화하도록 사전 최적화한 값.
> 추론 시에는 저장된 `thresholds.npy`를 그대로 사용한다.

---

## 9. 다이어그램 인덱스

| # | 유형 | 대상 |
|---|---|---|
| 1 | 클래스 | ML 코어 (`src/`) |
| 2 | 클래스 | API 레이어 (`api/`, Pydantic 스키마) |
| 3 | 시퀀스 | 학습 파이프라인 (`train.py`) |
| 4 | 시퀀스 | 단건 진단 요청 |
| 5 | 시퀀스 | 배치 처리 요청 |
| 6 | 컴포넌트 | 프론트엔드 Vue 컴포넌트 |
| 7 | 상태 | `DiagnosisService` 모델 로딩 |
| 8 | 활동 | 회귀값 → 등급 결정 |
