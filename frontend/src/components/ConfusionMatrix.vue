<script setup>
import { computed } from 'vue'

// 혼동행렬 히트맵 (zero-dep, CSS 그리드). 행=실제, 열=예측.
// 대각선이 진할수록 정확. 색 농도는 행 내 비율 기준.
const props = defineProps({
  matrix: { type: Array, default: () => [] }, // [[...], ...] N×N
})

const n = computed(() => props.matrix.length)
const labels = computed(() => Array.from({ length: n.value }, (_, i) => i + 1))

// 행별 합계로 정규화 → 0~1 비율
const rowSums = computed(() => props.matrix.map((r) => r.reduce((a, b) => a + b, 0)))

const cell = (r, c) => {
  const v = props.matrix[r][c]
  const total = rowSums.value[r] || 1
  const ratio = v / total
  const isDiag = r === c
  // 대각선=인디고, 비대각=슬레이트. 비율로 알파 조절.
  const alpha = 0.08 + ratio * 0.85
  const bg = isDiag
    ? `rgba(79,70,229,${alpha})`
    : `rgba(100,116,139,${0.05 + ratio * 0.6})`
  const fg = ratio > 0.5 ? '#ffffff' : '#475569'
  return { v, bg, fg, ratio }
}
</script>

<template>
  <div v-if="n" class="overflow-x-auto">
    <table class="border-collapse text-center text-xs">
      <thead>
        <tr>
          <th class="p-1"></th>
          <th class="p-1 font-medium text-slate-400" :colspan="n">예측 →</th>
        </tr>
        <tr>
          <th class="p-1 font-medium text-slate-500">실제 ↓</th>
          <th v-for="c in labels" :key="c" class="p-1 font-medium text-slate-500">
            {{ c }}
          </th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(row, r) in matrix" :key="r">
          <th class="p-1 font-medium text-slate-500">{{ labels[r] }}</th>
          <td v-for="(_, c) in row" :key="c" class="p-0">
            <div
              class="flex h-9 w-10 items-center justify-center tabular-nums"
              :style="{ backgroundColor: cell(r, c).bg, color: cell(r, c).fg }"
              :title="`실제 ${labels[r]} → 예측 ${labels[c]}: ${cell(r, c).v}건 (${(cell(r, c).ratio * 100).toFixed(1)}%)`"
            >
              {{ cell(r, c).v }}
            </div>
          </td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
