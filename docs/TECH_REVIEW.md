# 기술 검토 (Technical Review) — 생명보험 언더라이팅 진단

> Prudential Life Insurance Assessment 기반 **ML 모델 + 풀스택 웹 MVP** 통합 기술 검토.
> - **Part A — ML 모델**: 데이터·QWK 최적화·결측 전략·결과(OOF QWK **0.6645**). (작성 2026-06-06)
> - **Part B — 풀스택 웹 MVP**: Node 18 호환 스택·FastAPI·프론트·배치/통계 기능. (작성 2026-06-07)
> 제약: **Node 18 고정**, 백엔드 **conda `py311_pt`**.
> 최종 갱신: 2026-06-07 (배치 처리·통계 기능 추가 반영).

---
---

# Part A — ML 모델 기술 검토

> Prudential Life Insurance Assessment 기반 구현 기술 검토
> 작성일: 2026-06-06 · 검증: 25개 주장 → 23 confirmed / 2 refuted

---

## A1. 데이터셋 구조 (확정)

- **타깃 `Response`**: 1~8 **순서형(ordinal)** 리스크 등급. → **임계값(threshold) 7개**(N-1) 필요.
  - ⚠️ **순서 방향 미확정**: Kaggle 설명은 방향을 명시하지 않음. 실측상 등급 8이 32.8%로 최다(§A10.Q3) → 통상 **8=표준/우량체(가입 용이)** 로 해석되며 `diagnosis/report.py`도 `higher_is_better=True`로 가정. 최종 확정은 보장/보험료 상관 분석 후.
- **변수 ~126개 (총 128열 = Id + 126 features + Response)**, 혼합형:
  - 연속형: `Ins_Age`, `Ht`, `Wt`, `BMI`
  - 범주/더미: `Product_Info_*`, `Employment_Info_*`
  - **`Medical_History_1~41`** (41개)
  - **`Medical_Keyword_*`** 더미 변수 **48개**
- 결측 다수 + 우편향/불규칙 분포 → GBDT 적합 영역.
- 출처: https://github.com/AntonUBC/Prudential-Life-Insurance-Assessment , https://github.com/ffyu/Kaggle-Prudential-Life-Insurance-Assesment

---

## A2. QWK 최적화 — 핵심 패턴 ⭐ (대회 상위 솔루션 표준)

**회귀 → 임계값 튜닝** 방식이 지배적이고 가장 잘 입증됨:
1. 순서형 타깃을 **회귀(regression)** 로 학습 (연속값 예측, MSE 최소화).
2. **7개 cut-off 임계값을 QWK가 최대가 되도록 직접 최적화** → 연속 예측을 8개 등급으로 매핑.

- 구현:
  - `OptimizedRounder` (scipy **Nelder-Mead**)로 임계값 탐색.
  - 또는 `find_thresholds()` 식 좌표별 경계 미세조정(±0.001, QWK 재계산, early stopping).
- ⚠️ **refuted**: 특정 리더보드 QWK 수치(0.67456)는 검증 실패(0-3) → **인용 금지**. 기법 패턴 자체는 다중 레포로 확증됨.
- 출처: https://github.com/ffyu/Kaggle-Prudential-Life-Insurance-Assesment , https://medium.com/@nlztrk/quadratic-weighted-kappa-qwk-metric-and-how-to-optimize-it-062cc9121baa

---

## A3. 모델 선택 — GBDT가 강력한 기본값

- **TabZilla(NeurIPS 2023)** 등 벤치마크: GBDT(XGBoost/CatBoost)는 **왜곡·heavy-tail·불규칙 분포 tabular에서 NN보다 우수**, 큰 데이터에서 유리, 학습비용 대비 성능 경쟁력.
- Prudential(~59K행, ~127 혼합 변수)은 정확히 **GBDT 우위 구간**.
- → **베이스라인·주력 모델 = CatBoost/XGBoost 회귀 + 임계값 튜닝**.
- 출처: https://arxiv.org/pdf/2305.02997 , https://arxiv.org/html/2402.03970v2 , https://arxiv.org/pdf/2207.08815

---

## A4. 결측치 처리 — native NaN 우선 (imputation 불필요)

- **MIA (Missing Incorporated in Attribute)** = 트리의 native 결측 처리가 **고급 imputation(MICE/KNN) 동등 이상 + 훨씬 저비용**.
- 조건부 imputation(iterative/KNN)이 **단순 상수 대치보다 일관되게 낫지 않음**.
- **CatBoost** `nan_mode`: `Forbidden`/`Min`(기본)/`Max`, 전역·변수별 설정. **결측을 분리하는 split을 항상 후보로 고려** → NaN이 분기 결정에 정보로 작동.
- **XGBoost**: 결측에 대한 default split 방향 학습.
- ⚠️ 주의: **MNAR(의료 데이터)** 에서는 **결측 indicator/mask 추가**가 도움. (단 비용↑)
- 출처: https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/ , https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing

---

## A5. 순서형 딥러닝 (대안 트랙) — CORAL / CORN

- **CORAL** (Cao, Mirjalili, Raschka 2020, Pattern Recognition Letters 140:325-331): 순서형을 **K-1개 이진 과제**로 분해, **weight-sharing 제약**으로 rank-monotonicity 보장.
- **CORN** (Shi, Cao, Raschka 2021, arXiv:2111.08851): weight-sharing 제거, **조건부 학습셋 + 체인룰**로 rank consistency 달성 → 표현력 제약 해소(CORAL 개선판).
- 구현: `pip install coral-pytorch`. 표준 분류기를 3가지로 변경:
  1. 출력층 `num_classes-1` (K-way softmax 아님)
  2. `corn_loss(logits, labels, num_classes)`
  3. `corn_label_from_logits(logits)`
  - tabular MLP 튜토리얼(Cement) 존재 → 이미지/나이추정 외 적용 가능.
- ⚠️ **단, Prudential에서 CORAL/CORN이 튜닝된 GBDT를 이긴다는 직접 증거는 없음** → GBDT가 여전히 경쟁력~우위. 딥러닝은 **보조/비교 트랙**으로.
- 출처: https://github.com/Raschka-research-group/coral-pytorch , https://arxiv.org/abs/2111.08851 , https://arxiv.org/abs/1901.07884

---

## A6. 설명가능성 (SHAP) — 적용 가능하나 주의

- 다중/순서형 모델에 SHAP 적용 시 **인접 클래스 확률 변화에 대한 피처 기여**로 등급 경계 해석 가능.
- ⚠️ **핵심 경고**: SHAP 중요도는 **피처 표현/인코딩에 민감** — age를 히스토그램으로 인코딩하면 중요도 순위가 최대 20위까지 이동, 범주 병합으로 중요도가 ~0까지 떨어질 수 있음(조작 가능). → **논리적으로 동치인 인코딩 간에도 설명이 불안정**할 수 있음. 인코딩 고정·문서화 필수.
- ⚠️ **refuted**: "108개 연구 중 SHAP이 가장 흔한 XAI"라는 주장은 검증 실패(0-3) → 인용 금지.
- 출처: https://www.mdpi.com/2673-2688/7/6/203 , https://arxiv.org/pdf/2505.08345

---

## A7. 구현 권장 스택 (확정 기준)

```
주력 트랙:  CatBoost(또는 XGBoost) 회귀  → OptimizedRounder(7 thresholds, QWK 최대화)
결측 처리:  native NaN (CatBoost nan_mode) + (MNAR 의심 변수) missingness mask
평가:       Quadratic Weighted Kappa (주), MAE/혼동행렬(보조), CV로 임계값 누수 방지
설명:       SHAP (인코딩 고정·문서화, 인접등급 확률기여 해석)
대안 트랙:  CORN (coral-pytorch) — GBDT 대비 벤치마크 비교용
```

라이브러리: `catboost`, `xgboost`, `scikit-learn`, `scipy`(Nelder-Mead), `shap`, (선택)`coral-pytorch`, `pytorch`. 환경: **`py311_pt` 재사용**.

---

## A8. 미해결 질문 (다음 검토 대상) → ✅ 해결됨 (§A10 참조)

1. ✅ Prudential **변수별 결측 패턴** → §A10.Q1
2. ✅ **CORN/soft-kappa vs GBDT** → §A10.Q2
3. 🟡 **Response 8등급 클래스 불균형** → §A10.Q3 (부분 해결)
4. ✅ **임계값 최적화 + 누수 방지 CV** → §A10.Q4

---

## A9. 주의(caveats)

- Prudential 대회는 2015~2016년 → 구체적 수치/코드는 역사적. 회귀+임계값 패턴은 다중 레포로 확증됐으나 **개별 리더보드 수치는 신뢰 불가**.
- QWK/Prudential 근거 중 일부는 blog/repo 품질(다만 독립적으로 교차확인됨). 결측·GBDT·순서형DL·SHAP 근거는 **동료심사 1차 출처**(GigaScience, NeurIPS, PRL 등).
- MIA 우위는 **트리 예측 한정**(imputation 품질/통계적 추론용 아님).

---

## A10. 미해결 질문 해결 (Q1–Q4) — 2차 조사

> 검증: 25개 주장 → 20 confirmed / 5 killed. (일부 검증은 세션 한도로 abstain되었으나 2-0 통과분 포함)

### Q1. 변수별 결측 패턴 — ✅ 해결 (실측 수치 확보)

**가장 심하게 결측된 변수 (train 기준 결측률):**

| 변수 | 결측률 | 권장 처리 |
|---|---|---|
| `Medical_History_10` | **~99.06%** | 컬럼 제거 권장 |
| `Medical_History_32` | **~98.14%** | 컬럼 제거 권장 |
| `Medical_History_24` | **~93.60%** | 컬럼 제거 권장 |
| `Medical_History_15` | **~75.10%** | mask + 대치 |
| `Family_Hist_5` | **~70.41%** (41,811건) | mask + 대치 |
| `Family_Hist_3` | 34,241건 | mask + 대치 |
| `Family_Hist_2` | 28,656건 | mask + 대치 |
| `Insurance_History_5` | 25,396건 | mask + 대치 |
| `Family_Hist_4` | 19,184건 | mask + 대치 |

- **결측은 정보성(MNAR-like)**: 상위 솔루션이 **행별 null 개수(null-count) 피처**를 예측 신호로 사용 → 결측 자체가 시그널.
- **권장 전략 (실증 기반)**:
  1. `MH_10/24/32`처럼 ~90%+ 결측 컬럼은 **드롭** (top-2% 솔루션이 그렇게 함).
  2. 나머지 결측 컬럼은 **missing-indicator(고정값 대치 + 더미 mask)** 추가.
  3. mask는 **MCAR에서도 예측에 도움**, imputation+mask가 no-mask보다 우수(랭크 5.2/5.5 vs 7.5/9.2).
- ⚠️ **주의**: 고차원에서 **모든 변수에 무분별하게 indicator 추가 시 과적합** → **Selective MIM(SMIM)**: `Y` vs `R_j`(결측여부) **카이제곱 검정**으로 정보성 있는 변수에만 mask 추가.
- ⚠️ **refuted**: "Family_Hist_3/5가 가장 결측 심함(>50%)" 주장(SAS paper)은 검증 실패(0-3) → 위 easonlai EDA 수치 사용.
- 출처: https://github.com/easonlai/eda_for_prudential_life_insurance_sample_data , https://medium.com/time-to-fish/life-insurance-application-assessment-prediction-484910062678 , https://pmc.ncbi.nlm.nih.gov/articles/PMC9012100/ , https://arxiv.org/pdf/2211.09259 (SMIM) , https://arxiv.org/pdf/2407.19804

### Q2. CORN / soft-kappa vs GBDT — ✅ 해결 (GBDT 우위)

- **Prudential 직접 벤치마크**: LR/XGBoost/CatBoost/LightGBM/TabNet 비교에서 **XGBoost가 종합 최고** (Acc 0.5801, AUC 0.8678, F1 0.5070, **Cohen's Kappa 0.4622**). 딥러닝 **TabNet은 recall(0.5250) 한 지표만 우위** → 전반적으로 GBDT 우위.
- **미분가능 QWK loss(soft-kappa)**: weighted-kappa를 직접 손실로 쓰면 cross-entropy보다 순서형 성능↑ (de la Torre et al., Pattern Recognition Letters). **단, 이는 DL 내부 비교**이지 GBDT를 이긴다는 증거 아님.
- **모든 Prudential 상위 솔루션은 회귀+임계값 방식**(CORAL/CORN/soft-kappa 아님).
- **결론**: 주력은 **GBDT 회귀 + 임계값**. soft-kappa/CORN은 **DL 트랙 선택 시에만** 의미, GBDT 베이스라인을 넘기 어려움.
- 출처: https://link.springer.com/chapter/10.1007/978-3-031-96235-6_17 , https://www.sciencedirect.com/science/article/abs/pii/S0167865517301666 , https://github.com/Raschka-research-group/coral-pytorch

### Q3. 클래스 불균형 — ✅ 해결 (실데이터 실측, 2026-06-06)

**실측 `Response` 분포 (train 59,381행):**

| 등급 | 건수 | 비율 |
|---|---|---|
| 1 | 6,207 | 10.5% |
| 2 | 6,552 | 11.0% |
| 3 | **1,013** | **1.7%** (최소) |
| 4 | 1,428 | 2.4% |
| 5 | 5,432 | 9.1% |
| 6 | 11,233 | 18.9% |
| 7 | 8,027 | 13.5% |
| 8 | **19,489** | **32.8%** (최다) |

- **불균형비(max/min) = 19.2** — 강한 불균형. 등급 8(표준/우량체)이 1/3, 등급 3이 가장 희소.
- **핵심 통찰**: 상위 솔루션은 **클래스 가중을 쓰지 않음**. **회귀 + 임계값 최적화가 불균형을 자연 흡수**.
- **실증**: 본 baseline에서 클래스 가중 없이 임계값만으로 OOF QWK 0.6519 달성(§A12).

### Q4. 임계값 최적화 + 누수 방지 CV — ✅ 해결

**상위 솔루션의 알고리즘:**
| 솔루션 | 임계값 최적화 | 누수 안전성 |
|---|---|---|
| 2위 (zhurak) | scipy **Powell** (`fmin_powell`)로 QWK 최대화, 7개 offset | ⚠️ **train 예측에 in-sample 튜닝 → 누수 위험** |
| ffyu (top 2%) | 7개 cut-off로 QWK 최대화 | — |
| AntonUBC | label-specific offset, **4-fold CV로 튜닝** | ✅ **out-of-fold = 누수 안전** |

- **핵심 권장 (누수 방지)**:
  1. **임계값을 절대 in-sample(학습셋 예측)에 맞추지 말 것** — 검증 QWK 과대평가.
  2. **out-of-fold(OOF) 예측에 임계값 학습** → AntonUBC식 K-fold CV로 offset 튜닝.
  3. 알고리즘은 **Powell/Nelder-Mead(scipy)** 또는 좌표별 경계 탐색 모두 가능. `OptimizedRounder`(Nelder-Mead)가 표준 구현.
- **권장 파이프라인**: `StratifiedKFold` → 각 fold OOF 회귀예측 수집 → 전체 OOF에 대해 7개 임계값 최적화 → 홀드아웃 검증.
- 출처: https://github.com/zhurak/kaggle-prudential , https://github.com/AntonUBC/Prudential-Life-Insurance-Assessment , https://github.com/ffyu/Kaggle-Prudential-Life-Insurance-Assesment

---

## A11. 종합 업데이트 — 확정된 구현 결론

```
모델:      XGBoost/CatBoost 회귀 (GBDT가 Prudential에서 TabNet 등 DL 우위 — 실증)
결측:      MH_10/24/32 드롭(90%+) + 나머지 missing-indicator(mask) + SMIM(카이제곱 선별)
           + 행별 null-count 피처(결측=정보성 MNAR)
불균형:    클래스 가중 대신 임계값 최적화에 위임 (등급분포는 §A10.Q3에서 실측)
임계값:    OOF(out-of-fold) 예측에 7개 cut-off 최적화 (Powell/Nelder-Mead), in-sample 금지
평가:      QWK(주), CV로 임계값 누수 차단
DL 대안:   CORN(coral-pytorch) 또는 soft-kappa loss — GBDT 비교용, 우위 기대난망
```

---

## A12. Baseline 결과 (실데이터, 2026-06-06)

**데이터**: AntonUBC GitHub 레포 `data/data/` (train 59,381×128, test 19,765). Kaggle 경쟁 종료로 API 403 → GitHub raw에서 확보. 컬럼 구조는 연구와 정확히 일치.

**검증된 결측 수치 (연구 Q1 확증):**
| 변수 | 실측 결측률 |
|---|---|
| Medical_History_10 | 99.1% |
| Medical_History_32 | 98.1% |
| Medical_History_24 | 93.6% |
| Medical_History_15 | 75.1% |
| Family_Hist_5 | 70.4% |
| Family_Hist_3 | 57.7% |
| Family_Hist_2 | 48.3% |
| Insurance_History_5 | 42.8% |

**Baseline 파이프라인**: CatBoost 회귀(RMSE, native NaN) + 5-fold OOF + 임계값 최적화(Nelder-Mead).
- 전처리: MH_10/24/32 드롭, SMIM mask 10개, null_count → 최종 **134 피처**
- 최적 임계값: `[0.839, 3.639, 4.483, 4.899, 5.665, 6.240, 6.726]`
- **OOF QWK = 0.6519** | MAE = 1.277 | Acc = 0.373

**해석**: 단일 모델·기본 FE만으로 0.652. 문헌상 상위권 ~0.67–0.68(앙상블+정교한 FE). 개선 여지:
앙상블(XGB+RF+ET), 피처 엔지니어링(BMI×Age 등 상호작용, Medical_Keyword 합계), 하이퍼파라미터 튜닝, 임계값 CV 안정화.

---

## A13. QWK 개선 이력 (실데이터, 2026-06-06)

| 단계 | 구성 | OOF QWK | Δ |
|---|---|---|---|
| Baseline | CatBoost 단독, FE 없음, depth6 | 0.6519 | — |
| 1차 | +FE +앙상블(단순평균), depth6 | 0.6532 | +0.0013 |
| **2차** | **+depth7 +멀티리스타트 임계값 +스태킹비교** | **0.6628** | **+0.0109** |

**2차 멤버별 단독 QWK**: catboost 0.6609 · xgboost 0.6608 · histgbm 0.6562
- **단순평균 0.6628** > Ridge스택 0.6616 > 최고단일 0.6609 → 단순평균 채택(스태킹은 본 케이스서 손해).
- **최대 기여 요인**: 모델 **용량 증대(depth 6→7)** + **임계값 멀티-리스타트**. FE/앙상블 단독 효과는 작음.
- 1차에서 단순평균<최고단일이었으나, 멤버 강화 후 평균이 최고단일을 역전(앙상블 다양성 효과 발현).

**적용된 개선:**
1. 피처 엔지니어링(`src/features/engineer.py`): BMI×Age, Age²/BMI², Wt/Ht, Med_Keyword 합, Med_History 비결측수, Product_Info_2 문자/숫자 분해.
2. NaN-native GBDT 앙상블(`model.ensemble`): catboost+xgboost+histgbm OOF 평균.
3. `OptimizedRounder` 멀티-리스타트(n_restarts=8, 지터 초기값) — 임계값 국소최적 탈출.
4. Ridge 스태킹(`fit_stacker`, cross_val_predict로 누수 안전) — 평균과 비교 후 우월한 쪽 자동 선택.

**현재 위치**: 0.6628 — 문헌 상위권(~0.66–0.68) 진입. 추가 여지: 하이퍼파라미터 베이지안 튜닝(Optuna), 더 다양한 멤버(LightGBM/ExtraTrees+imputation), 분류+회귀 스택, 타깃 인코딩.

---

## A14. QWK 개선 3차 — Optuna 튜닝 + 멤버 다양화 (2026-06-06)

**Optuna 튜닝**(30 trials×3모델, 80/20 holdout QWK 목적): catboost/xgboost/lightgbm 모두 depth 8 선택.
**멤버 4개로 확장**: catboost + xgboost + lightgbm + histgbm (NaN-native).

| 멤버 단독 OOF QWK | catboost 0.6608 · xgboost 0.6564 · lightgbm 0.6604 · histgbm 0.6562 |
|---|---|
| 단순평균 | 0.6574 (약한 멤버가 평균을 끌어내림) |
| **Ridge 스태킹** | **0.6645** (weights: cat 0.42, lgbm 0.41, xgb 0.14, hist 0.05) ← **채택** |

**전체 진행**: 0.6519 → 0.6532 → 0.6628 → **0.6645** (baseline 대비 **+0.0126**).

**정직한 평가:**
- 3차 순이득은 **+0.0017**로 작음 — **0.664대에서 정체(plateau)**.
- **튜닝이 단일모델을 개선하지 못함**: xgboost는 오히려 0.6608→0.6564로 후퇴(단일 holdout 튜닝이 5-fold로 일반화 안 됨). catboost/lightgbm은 2차와 동급.
- **이번 순이득의 원천은 튜닝이 아니라 "lightgbm 멤버 추가 + Ridge 스태킹"**: 스태킹이 약한 xgboost/histgbm을 자동 저가중(0.14/0.05)하고 cat/lgbm에 의존 → 단순평균(0.6574)을 0.6645로 끌어올림.
- 1·2차에선 단순평균>스태킹이었으나, 멤버 다양성(4종)이 커지자 **스태킹>단순평균**으로 역전.

**결론/한계**: 단일 파이프라인 천장(~0.66)에 근접. 문헌 상위권(~0.67–0.68)은 수십 개 모델의 대규모 스태킹. 추가 개선은 비용 대비 효과 급감 → **현재 0.6645 모델을 운영 후보로 확정** 권장.

---
---

# Part B — 풀스택 웹 MVP 기술 검토 (Frontend + API)

> 기존 ML 백엔드(`backend/`, Prudential 회귀+임계값 모델, OOF QWK 0.6645)를
> **웹 진단 서비스 MVP**로 확장하기 위한 기술 검토.
> 작성일: 2026-06-07 · 제약: **Node 18 고정**, 백엔드 **conda `py311_pt`**
> ML 모델 자체의 검토는 위 **Part A** 참조.

---

## B0. 결론 요약 (TL;DR)

| 영역 | 결정 | 이유 |
|---|---|---|
| 모노레포 | `backend/`(Python·ML·API) + `frontend/`(Vue) | 관심사 분리, 독립 배포 |
| 프론트 빌드 | **Vite 5.4.x** + **@vitejs/plugin-vue 5.2.x** | Node 18 지원 마지막 안정 조합 |
| 프론트 프레임워크 | **Vue 3.5.x** | Node 엔진 제약 없음 |
| 스타일 | **Tailwind CSS 3.4.x** (PostCSS 방식) | **v4는 Node 20+ 요구 → 사용 불가** |
| API | **FastAPI + Uvicorn** (`py311_pt`) | 기존 추론 코드 재사용, async, 자동 OpenAPI |
| 연동 | dev: Vite proxy `/api`→`:8000` / 운영: CORS 화이트리스트 | 혼합 출처·CORS 회피 |
| 테스트 | **Vitest 3.2.x** | v4는 Node 20+ 요구 |

> ⚠️ **Node 18 고정이 스택 선택의 지배 변수다.** 2026년 기준 프론트 생태계 최신 메이저
> (Vite 7/8, plugin-vue 6, Tailwind 4, Vitest 4, create-vue 최신)는 모두 **Node 20.19+ / 22.12+**
> 를 요구한다. 아래 매트릭스의 "Node 18 ✅" 버전으로 **반드시 핀 고정**해야 한다.

---

## B1. 모노레포 구조

```
life-underwriting-diagnosis/
├── backend/                  # Python · ML · API (conda py311_pt)
│   ├── api/                  # FastAPI 서비스 레이어
│   │   ├── main.py           #   엔드포인트 (/api/health, /api/schema, /api/diagnose, /api/diagnose/batch, /api/metrics)
│   │   ├── service.py        #   아티팩트 로드 + 단건/배치 추론 + 저장 메트릭 (predict.py 재사용)
│   │   └── schemas.py        #   Pydantic 요청/응답 (단건·배치·메트릭)
│   ├── src/ …                # 기존 ML 파이프라인 (data/features/models/evaluation/diagnosis)
│   ├── train.py predict.py tune.py
│   ├── configs/ models/ data/ reports/ tests/ notebooks/ app/(streamlit)
│   └── requirements.txt      # + fastapi/uvicorn/pydantic/python-multipart 추가됨
├── frontend/                 # Vue 3 + Vite 5 + Tailwind 3 (Node 18)
│   ├── package.json (.nvmrc=18.20.8, engines ">=18.18 <19")
│   ├── vite.config.js (proxy /api → :8000)
│   ├── tailwind.config.js postcss.config.js
│   └── src/
│       ├── {main.js, App.vue, api.js, style.css}   # App.vue = 탭(단건/배치/모델성능)
│       └── components/
│           ├── ShapBar.vue ThresholdLine.vue       # 단건 진단 시각화
│           ├── GradeDistBar.vue ConfusionMatrix.vue # 통계 시각화
│           └── BatchPanel.vue MetricsPanel.vue      # 배치/성능 패널
├── README.md                 # 모노레포 안내
└── docs/                     # 기술 검토 문서
    └── TECH_REVIEW.md            # (본 문서) ML + 풀스택 통합 검토
```

- **상대 경로 안전성**: `backend/configs/config.yaml` 의 `model_dir: models`, `reports_dir: reports`,
  `raw_dir: data/raw` 는 **CWD 기준 상대경로**다. → 모든 백엔드 명령(`train.py`, `uvicorn`)은
  **`backend/` 디렉터리에서 실행**해야 한다. (이동 후 `pytest` 4건 통과로 검증함.)

---

## B2. 프론트엔드 — Node 18 호환성 매트릭스 (npm 레지스트리 `engines` 실측, 2026-06-07)

> 각 행은 `npm view <pkg> engines.node` 로 직접 조회한 **1차 출처**다(기억/추정 아님).

| 패키지 | 최신 메이저 | `engines.node` | **Node 18** | 본 프로젝트 채택 |
|---|---|---|---|---|
| **vite** | 8.0.16 | `^20.19.0 \|\| >=22.12.0` | ❌ | — |
| vite | 7.x | `^20.19.0 \|\| >=22.12.0` | ❌ | — |
| vite | 6.x | `^18 \|\| ^20 \|\| >=22` | ✅ | (가능, 차순위) |
| **vite** | **5.4.21** | `^18.0.0 \|\| >=20.0.0` | ✅ | **`^5.4.11` 채택** |
| **@vitejs/plugin-vue** | 6.x | `^20.19.0 \|\| >=22.12.0` | ❌ | — |
| **@vitejs/plugin-vue** | **5.2.4** | `^18.0.0 \|\| >=20.0.0` | ✅ | **`^5.2.1` 채택** (peer: `vite ^5 \|\| ^6`) |
| **vue** | **3.5.35** | (제약 없음) | ✅ | **`^3.5.13` 채택** |
| **tailwindcss** | 4.3.0 | (메타엔진 없음, 그러나 `@tailwindcss/oxide` → `node >=20`) | ❌ | — |
| **tailwindcss** | **3.4.19** | `>=14.0.0` | ✅ | **`^3.4.17` 채택** |
| postcss | 8.5.x | — | ✅ | `^8.4.49` |
| autoprefixer | 10.5.x | — | ✅ | `^10.4.20` |
| **vue-router** | 5.1.0 | peer `vite ^7 \|\| ^8` | ❌(간접) | — |
| **vue-router** | **4.6.4** | peer `vue ^3.2.0` | ✅ | (옵션) `^4.5.0` |
| **pinia** | **3.0.4** | (제약 없음, peer vue ^3.5.11) | ✅ | (옵션) `^3.0.4` |
| **axios** | **1.17.0** | (제약 없음) | ✅ | **`^1.7.9` 채택** |
| **chart.js** | **4.5.x** | (제약 없음) | ✅ | **`^4.5.1` 채택** |
| **vue-chartjs** | **5.3.x** | (제약 없음, peer chart.js ^4) | ✅ | **`^5.3.3` 채택** |
| **vitest** | 4.1.8 | `^20 \|\| ^22 \|\| >=24` | ❌ | — |
| **vitest** | **3.2.6** | `^18 \|\| ^20 \|\| >=22` | ✅ | **`^3.2.0` 채택** |
| create-vue (스캐폴더) | 3.22.3 | `^20.19.0 \|\| >=22.12.0` | ❌ | 미사용(수동 스캐폴딩) |

### 핵심 함정 (Node 18에서 반드시 피할 것)

1. **Tailwind v4 불가**: `tailwindcss@4` 메타패키지엔 `engines` 가 없지만, 실제 빌드는
   네이티브 엔진 `@tailwindcss/oxide`(`node >= 20`)에 의존한다 → Node 18에서 빌드 실패.
   **→ Tailwind v3.4.x + PostCSS 플러그인 방식**을 사용(본 스캐폴드 적용).
2. **`npm create vue` 불가**: create-vue 최신은 Node 20.19+ 요구 → Node 18에서 스캐폴딩 자체가 막힘.
   **→ 수동 스캐폴딩**으로 해결(이미 `frontend/`에 핀 고정 파일 생성 완료). Node 20 머신에서 생성
   후 버전 다운핀하는 방법도 있으나 비권장.
3. **vue-router 5 불가**: peer로 Vite 7/8(=Node 20+)을 요구. **→ vue-router 4.6.x** 사용.
4. **plugin-vue 6 / Vitest 4 불가**: 각각 Node 20.19+ 요구. **→ 5.2.x / 3.2.x.**

### 버전 고정 정책

- `frontend/.nvmrc` = `18.20.8` (현 환경 확인값), `package.json#engines` = `">=18.18 <19"`.
- 모든 의존성을 caret(`^`)으로 두되 **메이저는 위 표 값에서 절대 올리지 않는다**.
  CI/협업 시 `npm ci` + 커밋된 `package-lock.json` 으로 완전 재현.
- 업그레이드 트리거: **Node 20 LTS로 상향이 결정될 때만** Vite 6→7/8, Tailwind 3→4 등 일괄 이행.

---

## B3. 백엔드 API — FastAPI on `py311_pt`

### 설계 원칙
- **ML 로직 0 재작성**: `predict.py`(`load_artifacts`, `predict_grades`),
  `src.models.train.predict_ensemble`, `src.diagnosis.report.diagnose/explain_with_shap`를
  그대로 호출. API는 얇은 어댑터.
- **Lazy 싱글톤 로드**: 아티팩트(model/thresholds/preprocessor/meta)는 최초 요청 시 1회 로드
  → 프로세스 수명 동안 재사용(`functools.lru_cache`).
- **부분 입력 허용**: 전처리기 `transform`이 학습 컬럼(`feature_names_`)으로 자동 정합하고
  누락 컬럼은 NaN으로 채운다 → GBDT native 결측 처리. 입력은 일부 피처만 보내도 동작.
- **배치는 벡터화 재사용**: 배치 추론은 행별 루프가 아니라 단건과 동일한 벡터화 경로
  (`pre.transform` → `predict_ensemble` → `predict_grades`)를 전체 DataFrame에 한 번에 적용.

### 엔드포인트 (구현 완료, `backend/api/`)
| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/api/health` | `{status, model_ready}` — 아티팩트 존재 여부 |
| GET | `/api/schema` | 모델이 기대하는 원본 피처명 목록 + 등급 수 → 프론트 폼 자동 구성 |
| POST | `/api/diagnose` | `{features, explain, higher_is_better}` → `{grade, tier, guidance, score, thresholds, top_factors}` |
| POST | `/api/diagnose/batch` | CSV 파일 업로드 → `{rows[], summary, metrics?}`. 행별 등급/티어/점수 + 등급·티어 분포 통계. 정답(`Response`) 컬럼 동봉 시 QWK/MAE/Acc/혼동행렬 동시 산출 |
| GET | `/api/metrics` | 학습 시 저장된 OOF 성능 지표(`reports/oof_metrics.json`: QWK/MAE/Acc/혼동행렬) |
| (자동) | `/docs`, `/openapi.json` | FastAPI Swagger UI |

- 모델 미학습 시 진단/스키마/배치는 **503** 반환(가이드 메시지 포함). `health`는 항상 200.
- 배치 가드: CSV 파싱 실패 **400**, 빈 파일 **400**, 행 수 상한(`MAX_BATCH_ROWS=10000`) 초과 **413**.
- **배치 SHAP 미제공**: SHAP은 행별 비용이 커(O(n)) 배치에서는 제외. 개별 요인 분석은 단건 진단으로.

### 의존성 (`backend/requirements.txt` 추가됨)
```
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.6
python-multipart>=0.0.9   # CSV 배치 업로드(UploadFile)
```
→ `py311_pt` 에 설치(`conda activate py311_pt && pip install -r requirements.txt`).
Python 3.11 + FastAPI/Pydantic v2 조합은 안정 영역.

### 성능/운영 메모
- 첫 진단 요청은 아티팩트 로드(joblib + catboost/xgboost) 지연이 있음 → 기동 시 warm-up 호출 권장.
- SHAP(`explain=true`)은 비용이 큼 → 기본 off, 필요 시에만(단건 한정).
- 배치는 행 수에 비례해 메모리/응답 크기 증가 → 상한(`MAX_BATCH_ROWS`)으로 보호, 필요 시 조정.
- 운영: `uvicorn --workers N`(워커별 모델 메모리 복제 주의) 또는 gunicorn+uvicorn worker.

---

## B4. 연동 (Frontend ↔ API)

- **개발**: Vite dev 서버(5173) → `vite.config.js` proxy 가 `/api/*` 를 `http://localhost:8000`
  로 포워딩. 프론트는 동일 출처로 보이므로 CORS 불필요.
- **운영**: 프론트 정적 빌드(`dist/`)를 Nginx/CDN 또는 FastAPI `StaticFiles`로 서빙.
  교차 출처면 `CORSMiddleware` 화이트리스트(현재 dev용 `localhost:5173` 등록됨)를 운영 도메인으로 교체.
- 응답 계약: `axios` 인스턴스(`src/api.js`)가 `baseURL=/api`(또는 `VITE_API_BASE`) 사용.
  배치 업로드는 `FormData`(`multipart/form-data`)로 CSV 파일 전송.

---

## B5. 기능 범위

**포함 (구현 완료):**
1. 핵심 프로필 입력 폼(나이/신장/체중/BMI 등 정규화 피처) → 단건 진단 요청.
2. 등급(1~8) + 리스크 티어 + 가입 가이드 표시.
3. (옵션) SHAP 상위 영향 요인 표시(단건).
4. 모델 상태 표시(/health), 미학습 시 안내.
5. **배치 진단(CSV 업로드)** — 행별 등급 테이블 + CSV 내보내기. (`BatchPanel.vue`)
6. **통계 — 배치 요약**: 등급 분포 막대그래프, 티어/점수 요약 통계. (`GradeDistBar.vue`)
7. **통계 — 모델 성능**: 저장된 OOF QWK/MAE/Acc + 혼동행렬 히트맵. (`MetricsPanel.vue`, `ConfusionMatrix.vue`)
8. **배치 성능 지표**: 업로드 CSV에 정답(`Response`)이 있으면 QWK/혼동행렬 즉석 계산.
9. UI는 **탭 구성**(단건 진단 / 배치 처리 / 모델 성능)으로 `App.vue`에서 분기.

**제외 (차기):**
- 인증/사용자 계정, 진단 이력 저장(DB).
- 등급 방향(`higher_is_better`) EDA 확정 — 현재 `True` 가정(8=우량체). Part A §A10.Q3.
- 전체 126개 피처 폼화 → `/api/schema` 기반 동적 폼으로 확장 가능.
- 배치 SHAP(행별 비용) — 대량 처리 시 비용 문제로 보류.

---

## B6. 리스크 & 주의

| 리스크 | 영향 | 완화 |
|---|---|---|
| Node 18 EOL(2025-04 이후 보안패치 종료) | 보안/생태계 정체 | 단기 핀 고정 유지, **Node 20 LTS 이전 로드맵 명시** |
| Tailwind v3 신규 기능 미수혜 | 사소 | v3.4도 충분; Node 20 상향 시 v4 이행 |
| 모델 등급 방향 미확정 | 진단 문구 오해 | EDA 후 `higher_is_better` 조정, "참고용" 고지 유지 |
| 첫 요청 지연(콜드 스타트) | UX | 기동 warm-up, 로딩 표시 |
| SHAP 비용/안정성 | 응답 지연/예외 | 기본 off, 예외 시 빈 배열 폴백(구현됨), 배치 제외 |
| 대용량 배치 업로드 | 메모리/응답 크기 | 행 수 상한(413) + 향후 스트리밍/페이지네이션 검토 |

---

## B7. 실행 방법

```bash
# ── 백엔드 API (터미널 1) ──────────────────────────
cd backend
conda activate py311_pt
pip install -r requirements.txt          # fastapi/uvicorn/pydantic/python-multipart 포함
python train.py --config configs/config.yaml   # (최초 1회) models/ 아티팩트 생성
uvicorn api.main:app --reload --port 8000
#   → http://localhost:8000/docs (Swagger)

# ── 프론트엔드 (터미널 2) ──────────────────────────
cd frontend
nvm use                                   # .nvmrc → Node 18.20.8
npm install                               # 핀 고정 버전 설치
npm run dev
#   → http://localhost:5173  (/api 는 :8000 으로 프록시)
```

---

## B8. 결과 도식화(차트) 검토 — 결론: 가능 (구현·검증 완료)

**무엇을 그릴 수 있나** (모델 구조상 사용 가능한 데이터):
| 시각화 | 데이터 출처 | 비고 |
|---|---|---|
| **SHAP 발산형 가로 막대** | `top_factors`(부호 있는 기여도) | SHAP 표준 시각화. 부호별 색(▲상향/▼하향). `ShapBar.vue` |
| **점수 vs 임계값 선형 차트** | `score` + `thresholds` | 회귀+임계값 의사결정 설명 — 점수가 어느 등급 구간에 떨어지는지. `ThresholdLine.vue` |
| **등급 분포 막대** | 배치 `summary.grade_distribution` | 업로드 집단의 등급 1~8 분포. `GradeDistBar.vue` |
| **혼동행렬 히트맵** | `metrics.confusion_matrix` (저장 OOF 또는 배치) | 행=실제/열=예측, 행별 비율로 농도. 무의존 CSS. `ConfusionMatrix.vue` |
| 등급 게이지(1~8) | `grade` | 선택. Chart.js엔 네이티브 게이지 없음 → ECharts/SVG |
- ⚠️ **불가**: 본 모델은 **회귀+임계값**이라 **클래스 확률 분포(파이/스택 막대)는 없음**.
  "확률"이 필요하면 분류 헤드 추가 또는 점수→경계 거리 기반 근사가 필요.

**라이브러리 — Node 18 호환성 (npm `engines` 실측):** chart.js 4.5 / vue-chartjs 5.3 /
echarts 6.1 / vue-echarts 8.0 / apexcharts 5.14 **모두 `engines.node` 제약 없음**,
peer는 Vue ^3만 요구 → **전부 Node 18/Vite 5에서 설치·동작 가능**.
- **채택: Chart.js 4.5 + vue-chartjs 5.3** (경량·트리셰이킹, 막대차트 최적).
- 게이지/복합 차트가 많아지면 ECharts 고려(번들 ~1MB). 단순 도형(임계값 선·혼동행렬)은 **무의존 SVG/CSS**로 충분.

**구현 (검증 완료):**
- `frontend/src/components/ShapBar.vue` — Chart.js 가로 막대(부호별 색).
- `frontend/src/components/ThresholdLine.vue` — 무의존 SVG, 8개 등급 구간 + 점수 마커.
- `frontend/src/components/GradeDistBar.vue` — Chart.js 등급 분포 막대.
- `frontend/src/components/ConfusionMatrix.vue` — 무의존 CSS 히트맵(행별 비율 농도).
- `backend/api`: `DiagnoseResponse`에 **`thresholds`** 필드, 배치/메트릭 응답 스키마 추가.
- 브라우저/빌드 검증: 프로덕션 빌드 73 modules 통과, 엔드포인트(단건·배치·메트릭) 프록시 경유 정상 응답.

---

## B9. 검증 로그 (본 검토에서 실제 확인)

- ✅ Node `v18.20.8` (nvm default 18), conda `py311_pt` 존재 — 환경 실측.
- ✅ 백엔드 코드 `backend/` 이동 후 `pytest -q` **4 passed** (상대경로 무손상).
- ✅ 프론트 버전 매트릭스 — npm 레지스트리 `engines.node` 직접 조회로 확정.
- ✅ FastAPI 서비스가 기존 `predict.py`/`src` 인터페이스(`_null_count_cols`, `transform` 자동 정합,
  `predict_ensemble(meta=)`)와 정합하도록 작성.
- ✅ 배치 엔드포인트: 라벨 없는 CSV(test) → 등급/분포, 라벨 포함 CSV(train) → metrics(QWK 포함) 동시 산출 확인.
- ✅ `/api/metrics`: 저장된 `oof_metrics.json`(QWK 0.6645) 반환 확인. Vite 프록시(5173) 경유 정상.
- ✅ 프론트 프로덕션 빌드 통과(73 modules), 신규 컴포넌트 4종 렌더.
