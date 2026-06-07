<script setup>
import { computed } from 'vue'
import { Bar } from 'vue-chartjs'
import {
  Chart as ChartJS,
  BarElement,
  CategoryScale,
  LinearScale,
  Tooltip,
} from 'chart.js'

// 필요한 컨트롤러/요소만 등록 → 번들 최소화 (트리셰이킹)
ChartJS.register(BarElement, CategoryScale, LinearScale, Tooltip)

const props = defineProps({
  factors: { type: Array, default: () => [] },
})

const chartData = computed(() => ({
  labels: props.factors.map((f) => f.name),
  datasets: [
    {
      data: props.factors.map((f) => f.value),
      backgroundColor: props.factors.map((f) =>
        f.value > 0 ? 'rgba(16,185,129,0.85)' : 'rgba(244,63,94,0.85)',
      ),
      borderRadius: 4,
      barThickness: 18,
    },
  ],
}))

const options = {
  indexAxis: 'y', // 가로 막대 (SHAP 표준)
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { display: false },
    tooltip: {
      callbacks: {
        label: (ctx) => ` SHAP ${ctx.parsed.x >= 0 ? '+' : ''}${ctx.parsed.x.toFixed(3)}`,
      },
    },
  },
  scales: {
    x: { grid: { color: '#f1f5f9' }, ticks: { font: { size: 10 } } },
    y: { grid: { display: false }, ticks: { font: { size: 11 } } },
  },
}
</script>

<template>
  <div class="h-56">
    <Bar :data="chartData" :options="options" />
  </div>
</template>
