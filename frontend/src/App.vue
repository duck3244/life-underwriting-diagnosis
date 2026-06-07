<script setup>
import { reactive, ref } from 'vue'
import { diagnose } from './api'
import BatchPanel from './components/BatchPanel.vue'
import MetricsPanel from './components/MetricsPanel.vue'
import ShapBar from './components/ShapBar.vue'
import ThresholdLine from './components/ThresholdLine.vue'

// 탭: 단건 진단 / 배치 처리 / 모델 성능
const tabs = [
  { key: 'single', label: '단건 진단' },
  { key: 'batch', label: '배치 처리' },
  { key: 'metrics', label: '모델 성능' },
]
const activeTab = ref('single')

// MVP 데모용 핵심 입력. Prudential 피처는 정규화([0,1])된 값이며,
// 누락 피처는 백엔드에서 NaN 처리(GBDT native 결측) 되므로 일부만 채워도 동작한다.
const form = reactive({
  Ins_Age: 0.4,
  Ht: 0.7,
  Wt: 0.3,
  BMI: 0.45,
  Product_Info_4: 0.3,
  Employment_Info_1: 0.05,
  Medical_History_1: 4,
})

const explain = ref(true)
const loading = ref(false)
const error = ref('')
const result = ref(null)

async function submit() {
  loading.value = true
  error.value = ''
  result.value = null
  try {
    // 숫자 변환(빈 값은 제외 → 백엔드 NaN 처리)
    const features = {}
    for (const [k, v] of Object.entries(form)) {
      if (v !== '' && v !== null) features[k] = Number(v)
    }
    result.value = await diagnose(features, { explain: explain.value })
  } catch (e) {
    error.value = e?.response?.data?.detail ?? e.message ?? '요청 실패'
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="min-h-screen bg-slate-50 py-10 px-4">
    <div class="mx-auto max-w-2xl">
      <header class="mb-6">
        <h1 class="text-2xl font-bold text-slate-800">생명보험 언더라이팅 진단</h1>
        <p class="text-sm text-slate-500">
          Prudential 기반 · 회귀+임계값(QWK) 모델 · 결과는 참고용
        </p>
      </header>

      <!-- 탭 네비게이션 -->
      <nav class="mb-6 flex gap-1 rounded-lg bg-white p-1 shadow-sm">
        <button
          v-for="t in tabs"
          :key="t.key"
          type="button"
          class="flex-1 rounded-md px-4 py-2 text-sm font-medium transition"
          :class="activeTab === t.key
            ? 'bg-indigo-600 text-white'
            : 'text-slate-600 hover:bg-slate-50'"
          @click="activeTab = t.key"
        >
          {{ t.label }}
        </button>
      </nav>

      <!-- 단건 진단 -->
      <template v-if="activeTab === 'single'">
      <form
        class="grid grid-cols-1 gap-4 rounded-xl bg-white p-6 shadow sm:grid-cols-2"
        @submit.prevent="submit"
      >
        <label v-for="(_, key) in form" :key="key" class="flex flex-col text-sm">
          <span class="mb-1 font-medium text-slate-600">{{ key }}</span>
          <input
            v-model="form[key]"
            type="number"
            step="any"
            class="rounded-md border border-slate-300 px-3 py-2 focus:border-indigo-500 focus:outline-none"
          />
        </label>

        <label class="col-span-full flex items-center gap-2 text-sm text-slate-600">
          <input v-model="explain" type="checkbox" class="h-4 w-4" />
          SHAP 주요 영향 요인 포함
        </label>

        <button
          type="submit"
          :disabled="loading"
          class="col-span-full rounded-md bg-indigo-600 px-4 py-2.5 font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        >
          {{ loading ? '진단 중…' : '진단하기' }}
        </button>
      </form>

      <p v-if="error" class="mt-4 rounded-md bg-red-50 p-3 text-sm text-red-700">
        {{ error }}
      </p>

      <section v-if="result" class="mt-6 rounded-xl bg-white p-6 shadow">
        <div class="flex items-baseline justify-between">
          <h2 class="text-lg font-semibold text-slate-800">예측 결과</h2>
          <span class="text-3xl font-bold text-indigo-600">{{ result.grade }} / 8</span>
        </div>
        <p class="mt-1 font-medium text-slate-700">{{ result.tier }}</p>
        <p class="mt-1 text-sm text-slate-600">{{ result.guidance }}</p>

        <!-- 등급 임계값 선상의 회귀 점수 위치 (SVG, zero-dep) -->
        <div v-if="result.thresholds?.length" class="mt-4">
          <h3 class="mb-1 text-sm font-semibold text-slate-700">등급 구간 내 점수 위치</h3>
          <ThresholdLine
            :score="result.score"
            :thresholds="result.thresholds"
            :grade="result.grade"
          />
        </div>

        <!-- SHAP 주요 영향 요인 막대 차트 (Chart.js) -->
        <div v-if="result.top_factors?.length" class="mt-5">
          <h3 class="mb-2 text-sm font-semibold text-slate-700">주요 영향 요인 (SHAP)</h3>
          <ShapBar :factors="result.top_factors" />
          <p class="mt-1 text-center text-xs text-slate-400">
            <span class="text-emerald-600">▲ 등급 상향(+)</span> ·
            <span class="text-rose-600">▼ 등급 하향(−)</span> 기여
          </p>
        </div>

        <p class="mt-4 text-xs text-slate-400">
          ※ 본 진단은 참고용이며 실제 인수는 보험사 심사 규정을 따릅니다.
        </p>
      </section>
      </template>

      <!-- 배치 처리 -->
      <BatchPanel v-else-if="activeTab === 'batch'" />

      <!-- 모델 성능 -->
      <MetricsPanel v-else-if="activeTab === 'metrics'" />
    </div>
  </div>
</template>
