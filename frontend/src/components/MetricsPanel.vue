<script setup>
import { onMounted, ref } from 'vue'
import { getMetrics } from '../api'
import ConfusionMatrix from './ConfusionMatrix.vue'

// 학습 시 저장된 OOF(out-of-fold) 성능 지표 표시.
const loading = ref(true)
const error = ref('')
const metrics = ref(null)

onMounted(async () => {
  try {
    metrics.value = await getMetrics()
  } catch (e) {
    error.value = e?.response?.data?.detail ?? e.message ?? '메트릭 로드 실패'
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <section class="rounded-xl bg-white p-6 shadow">
    <h2 class="text-lg font-semibold text-slate-800">모델 성능 (OOF)</h2>
    <p class="text-sm text-slate-500">
      학습 교차검증(out-of-fold) 기준 · 대회 공식 지표는 QWK
    </p>

    <p v-if="loading" class="mt-4 text-sm text-slate-500">불러오는 중…</p>
    <p v-else-if="error" class="mt-4 rounded-md bg-red-50 p-3 text-sm text-red-700">
      {{ error }}
    </p>

    <template v-else-if="metrics">
      <div class="mt-4 grid grid-cols-3 gap-3">
        <div class="rounded-lg bg-indigo-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">QWK</div>
          <div class="text-2xl font-bold text-indigo-600">{{ metrics.qwk.toFixed(4) }}</div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">MAE</div>
          <div class="text-2xl font-bold text-slate-700">{{ metrics.mae.toFixed(3) }}</div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">정확도</div>
          <div class="text-2xl font-bold text-slate-700">
            {{ (metrics.accuracy * 100).toFixed(1) }}%
          </div>
        </div>
      </div>

      <div v-if="metrics.confusion_matrix?.length" class="mt-6">
        <h3 class="mb-2 text-sm font-semibold text-slate-700">혼동행렬</h3>
        <ConfusionMatrix :matrix="metrics.confusion_matrix" />
        <p class="mt-2 text-xs text-slate-400">
          행=실제 등급, 열=예측 등급. 대각선(진한 셀)이 정확 예측.
        </p>
      </div>
    </template>
  </section>
</template>
