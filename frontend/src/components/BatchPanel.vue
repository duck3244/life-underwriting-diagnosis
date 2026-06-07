<script setup>
import { computed, ref } from 'vue'
import { diagnoseBatch } from '../api'
import ConfusionMatrix from './ConfusionMatrix.vue'
import GradeDistBar from './GradeDistBar.vue'

// CSV 업로드 → 행별 등급 + 요약 통계(+라벨 동봉 시 성능 지표).
const file = ref(null)
const fileName = ref('')
const loading = ref(false)
const error = ref('')
const result = ref(null)

function onFile(e) {
  const f = e.target.files?.[0] ?? null
  file.value = f
  fileName.value = f?.name ?? ''
  error.value = ''
}

async function submit() {
  if (!file.value) {
    error.value = 'CSV 파일을 선택하세요.'
    return
  }
  loading.value = true
  error.value = ''
  result.value = null
  try {
    result.value = await diagnoseBatch(file.value)
  } catch (e) {
    error.value = e?.response?.data?.detail ?? e.message ?? '배치 처리 실패'
  } finally {
    loading.value = false
  }
}

const rows = computed(() => result.value?.rows ?? [])

// 결과 테이블 → CSV 다운로드
function downloadCsv() {
  const header = 'id,grade,tier,score'
  const lines = rows.value.map(
    (r) => `${r.id},${r.grade},"${r.tier}",${r.score.toFixed(6)}`,
  )
  const blob = new Blob([[header, ...lines].join('\n')], {
    type: 'text/csv;charset=utf-8;',
  })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = 'diagnosis_batch.csv'
  a.click()
  URL.revokeObjectURL(url)
}
</script>

<template>
  <div class="space-y-6">
    <section class="rounded-xl bg-white p-6 shadow">
      <h2 class="text-lg font-semibold text-slate-800">배치 진단 (CSV)</h2>
      <p class="text-sm text-slate-500">
        Prudential 원본 스키마 CSV 업로드 → 행별 등급 + 분포 통계.
        정답(Response) 컬럼이 있으면 성능 지표도 계산됩니다.
      </p>

      <div class="mt-4 flex flex-wrap items-center gap-3">
        <label
          class="cursor-pointer rounded-md border border-slate-300 px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-50"
        >
          파일 선택
          <input type="file" accept=".csv" class="hidden" @change="onFile" />
        </label>
        <span class="text-sm text-slate-500">{{ fileName || '선택된 파일 없음' }}</span>
        <button
          type="button"
          :disabled="loading || !file"
          class="ml-auto rounded-md bg-indigo-600 px-4 py-2 font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          @click="submit"
        >
          {{ loading ? '처리 중…' : '진단 실행' }}
        </button>
      </div>

      <p v-if="error" class="mt-4 rounded-md bg-red-50 p-3 text-sm text-red-700">
        {{ error }}
      </p>
    </section>

    <!-- 요약 통계 -->
    <section v-if="result" class="rounded-xl bg-white p-6 shadow">
      <h3 class="text-base font-semibold text-slate-800">요약 통계</h3>
      <div class="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">건수</div>
          <div class="text-xl font-bold text-slate-700">{{ result.summary.count }}</div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">평균 점수</div>
          <div class="text-xl font-bold text-slate-700">
            {{ result.summary.score_mean.toFixed(2) }}
          </div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">최저</div>
          <div class="text-xl font-bold text-slate-700">
            {{ result.summary.score_min.toFixed(2) }}
          </div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">최고</div>
          <div class="text-xl font-bold text-slate-700">
            {{ result.summary.score_max.toFixed(2) }}
          </div>
        </div>
      </div>

      <div class="mt-5">
        <h4 class="mb-2 text-sm font-semibold text-slate-700">등급 분포</h4>
        <GradeDistBar :distribution="result.summary.grade_distribution" />
      </div>
    </section>

    <!-- 배치 성능 지표 (라벨 동봉 시) -->
    <section v-if="result?.metrics" class="rounded-xl bg-white p-6 shadow">
      <h3 class="text-base font-semibold text-slate-800">배치 성능 지표</h3>
      <p class="text-sm text-slate-500">업로드한 데이터의 정답(Response) 기준</p>
      <div class="mt-3 grid grid-cols-3 gap-3">
        <div class="rounded-lg bg-indigo-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">QWK</div>
          <div class="text-2xl font-bold text-indigo-600">
            {{ result.metrics.qwk.toFixed(4) }}
          </div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">MAE</div>
          <div class="text-2xl font-bold text-slate-700">
            {{ result.metrics.mae.toFixed(3) }}
          </div>
        </div>
        <div class="rounded-lg bg-slate-50 p-3 text-center">
          <div class="text-xs font-medium text-slate-500">정확도</div>
          <div class="text-2xl font-bold text-slate-700">
            {{ (result.metrics.accuracy * 100).toFixed(1) }}%
          </div>
        </div>
      </div>
      <div v-if="result.metrics.confusion_matrix?.length" class="mt-5">
        <h4 class="mb-2 text-sm font-semibold text-slate-700">혼동행렬</h4>
        <ConfusionMatrix :matrix="result.metrics.confusion_matrix" />
      </div>
    </section>

    <!-- 행별 결과 테이블 -->
    <section v-if="rows.length" class="rounded-xl bg-white p-6 shadow">
      <div class="flex items-center justify-between">
        <h3 class="text-base font-semibold text-slate-800">행별 결과</h3>
        <button
          type="button"
          class="rounded-md border border-slate-300 px-3 py-1.5 text-sm font-medium text-slate-600 hover:bg-slate-50"
          @click="downloadCsv"
        >
          CSV 내보내기
        </button>
      </div>
      <div class="mt-3 max-h-96 overflow-auto rounded-md border border-slate-200">
        <table class="w-full text-left text-sm">
          <thead class="sticky top-0 bg-slate-50 text-slate-500">
            <tr>
              <th class="px-3 py-2 font-medium">ID</th>
              <th class="px-3 py-2 font-medium">등급</th>
              <th class="px-3 py-2 font-medium">티어</th>
              <th class="px-3 py-2 font-medium">점수</th>
            </tr>
          </thead>
          <tbody class="divide-y divide-slate-100">
            <tr v-for="r in rows" :key="r.id" class="hover:bg-slate-50">
              <td class="px-3 py-1.5 tabular-nums text-slate-600">{{ r.id }}</td>
              <td class="px-3 py-1.5 font-semibold text-indigo-600">{{ r.grade }}</td>
              <td class="px-3 py-1.5 text-slate-600">{{ r.tier }}</td>
              <td class="px-3 py-1.5 tabular-nums text-slate-500">
                {{ r.score.toFixed(3) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </div>
</template>
