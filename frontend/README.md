# Frontend — 생명보험 언더라이팅 진단 (Vue 3 + Vite 5 + Tailwind 3)

**Node 18 고정** 환경용으로 핀 고정된 스캐폴드. 버전 선택 근거는
[`../docs/TECH_REVIEW.md`](../docs/TECH_REVIEW.md) Part B §B2,
구조/컴포넌트 다이어그램은 [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) §7 ·
[`../docs/UML.md`](../docs/UML.md) §6 참조.

## 기능 (탭 구성)
`App.vue`가 3개 탭으로 분기한다.
- **단건 진단** — 프로필 입력 폼 → 등급/티어/가이드 + 점수 위치(`ThresholdLine`) + SHAP 요인(`ShapBar`).
- **배치 처리** — CSV 업로드 → 행별 등급 표 + CSV 내보내기 + 등급 분포(`GradeDistBar`).
  정답(`Response`) 컬럼이 있으면 QWK/혼동행렬(`ConfusionMatrix`)도 표시.
- **모델 성능** — 저장된 OOF 지표(QWK/MAE/정확도) + 혼동행렬 히트맵(`MetricsPanel`).

## 요구 환경
- Node **18.x** (`.nvmrc` = 18.20.8) — `nvm use` 권장.
- Vite 7/8·plugin-vue 6·Tailwind 4·Vitest 4·vue-router 5 는 **Node 20+ 요구 → 금지**.

## 설치 & 실행
```bash
nvm use            # Node 18.20.8
npm install        # package.json 핀 버전
npm run dev        # http://localhost:5173  (/api → :8000 프록시)
npm run build      # dist/
npm run preview
```
> 백엔드 API(`backend/`, FastAPI on :8000)가 먼저 떠 있어야 진단이 동작한다.

## 구조
```
src/
  main.js     앱 진입점 (createApp(App).mount)
  App.vue     탭 컨테이너 (단건 / 배치 / 모델 성능)
  api.js      axios 클라이언트 — diagnose · diagnoseBatch · getMetrics · getHealth
  style.css   Tailwind 디렉티브
  components/
    ShapBar.vue          SHAP 발산형 가로 막대 (Chart.js)
    ThresholdLine.vue    점수 vs 임계값 위치 (무의존 SVG)
    GradeDistBar.vue     배치 등급 분포 막대 (Chart.js)
    ConfusionMatrix.vue  혼동행렬 히트맵 (무의존 CSS)
    BatchPanel.vue       CSV 업로드 + 요약/표/내보내기
    MetricsPanel.vue     저장된 OOF 성능 지표
vite.config.js   plugin-vue + /api 프록시
tailwind.config.js / postcss.config.js
```

## 스택 (핀)
vue ^3.5 · vite ^5.4 · @vitejs/plugin-vue ^5.2 · tailwindcss ^3.4 ·
postcss ^8.4 · autoprefixer ^10.4 · axios ^1.7 · chart.js ^4.5 ·
vue-chartjs ^5.3 · vitest ^3.2
