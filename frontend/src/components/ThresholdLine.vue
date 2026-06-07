<script setup>
import { computed } from 'vue'

// 회귀 점수(score)가 7개 임계값으로 나뉜 1~8 등급 구간 중 어디에 위치하는지 도식화.
// 회귀+임계값 모델의 의사결정을 시각적으로 설명한다.
const props = defineProps({
  score: { type: Number, required: true },
  thresholds: { type: Array, default: () => [] }, // 오름차순 7개
  grade: { type: Number, required: true },
})

const W = 320
const H = 70
const ML = 12
const TRACK = W - ML * 2
const yTrack = 42

const ok = computed(() => props.thresholds.length >= 1)

const domain = computed(() => {
  const xs = props.thresholds
  const lo = Math.min(props.score, xs[0])
  const hi = Math.max(props.score, xs[xs.length - 1])
  const pad = (hi - lo) * 0.12 || 0.5
  return { min: lo - pad, max: hi + pad }
})

const mapX = (v) => {
  const { min, max } = domain.value
  return ML + ((v - min) / (max - min)) * TRACK
}

// 8개 등급 구간 [경계 사이]
const regions = computed(() => {
  const xs = props.thresholds
  const bounds = [domain.value.min, ...xs, domain.value.max]
  const out = []
  for (let i = 0; i < bounds.length - 1; i++) {
    const x1 = mapX(bounds[i])
    const x2 = mapX(bounds[i + 1])
    out.push({ grade: i + 1, x: x1, w: Math.max(0, x2 - x1), cx: (x1 + x2) / 2 })
  }
  return out
})

const ticks = computed(() =>
  props.thresholds.map((t) => ({ x: mapX(t), label: t.toFixed(2) })),
)

const scoreX = computed(() => mapX(props.score))
</script>

<template>
  <div v-if="ok" class="w-full">
    <svg :viewBox="`0 0 ${W} ${H}`" class="w-full" role="img"
         aria-label="회귀 점수와 등급 임계값 위치">
      <!-- 등급 구간 -->
      <g v-for="r in regions" :key="r.grade">
        <rect
          :x="r.x" :y="yTrack - 8" :width="r.w" height="16"
          :fill="r.grade === grade ? '#6366f1' : (r.grade % 2 ? '#eef2ff' : '#f8fafc')"
          :opacity="r.grade === grade ? 0.9 : 1"
          stroke="#e2e8f0" stroke-width="0.5"
        />
        <text :x="r.cx" :y="yTrack + 3.5" text-anchor="middle"
              :fill="r.grade === grade ? '#ffffff' : '#94a3b8'"
              font-size="8" font-weight="600">{{ r.grade }}</text>
      </g>

      <!-- 임계값 눈금 -->
      <g v-for="(t, i) in ticks" :key="i">
        <line :x1="t.x" :y1="yTrack - 11" :x2="t.x" :y2="yTrack + 11"
              stroke="#cbd5e1" stroke-width="0.7" />
        <text :x="t.x" :y="yTrack + 22" text-anchor="middle" fill="#94a3b8"
              font-size="6.5">{{ t.label }}</text>
      </g>

      <!-- 점수 마커 -->
      <line :x1="scoreX" :y1="yTrack - 18" :x2="scoreX" :y2="yTrack + 11"
            stroke="#4f46e5" stroke-width="1.4" />
      <polygon
        :points="`${scoreX - 4},${yTrack - 18} ${scoreX + 4},${yTrack - 18} ${scoreX},${yTrack - 12}`"
        fill="#4f46e5" />
      <text :x="scoreX" :y="yTrack - 21" text-anchor="middle" fill="#4f46e5"
            font-size="7" font-weight="700">{{ score.toFixed(2) }}</text>
    </svg>
    <p class="mt-1 text-center text-xs text-slate-400">
      회귀 점수 위치 → 등급 <span class="font-semibold text-indigo-600">{{ grade }}</span> 구간
    </p>
  </div>
</template>
