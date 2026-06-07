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

ChartJS.register(BarElement, CategoryScale, LinearScale, Tooltip)

// 배치 결과의 등급(1~8) 분포 막대그래프.
const props = defineProps({
  distribution: { type: Array, default: () => [] }, // [{grade, count}]
})

const chartData = computed(() => ({
  labels: props.distribution.map((d) => `등급 ${d.grade}`),
  datasets: [
    {
      data: props.distribution.map((d) => d.count),
      backgroundColor: 'rgba(99,102,241,0.85)',
      borderRadius: 4,
    },
  ],
}))

const options = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { display: false },
    tooltip: { callbacks: { label: (ctx) => ` ${ctx.parsed.y} 건` } },
  },
  scales: {
    x: { grid: { display: false }, ticks: { font: { size: 10 } } },
    y: {
      beginAtZero: true,
      grid: { color: '#f1f5f9' },
      ticks: { precision: 0, font: { size: 10 } },
    },
  },
}
</script>

<template>
  <div class="h-56">
    <Bar :data="chartData" :options="options" />
  </div>
</template>
