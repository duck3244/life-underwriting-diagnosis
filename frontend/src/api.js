import axios from 'axios'

// Vite dev proxy(/api → :8000) 사용. 운영에서는 VITE_API_BASE 로 교체 가능.
const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE ?? '/api',
})

export const getHealth = () => api.get('/health').then((r) => r.data)

export const diagnose = (features, { explain = false } = {}) =>
  api.post('/diagnose', { features, explain }).then((r) => r.data)

// CSV 파일 배치 진단 — 행별 등급 + 요약 통계(+라벨 동봉 시 성능 지표)
export const diagnoseBatch = (file) => {
  const fd = new FormData()
  fd.append('file', file)
  return api
    .post('/diagnose/batch', fd, {
      headers: { 'Content-Type': 'multipart/form-data' },
    })
    .then((r) => r.data)
}

// 학습 시 저장된 OOF 성능 지표(QWK/MAE/Acc/혼동행렬)
export const getMetrics = () => api.get('/metrics').then((r) => r.data)
