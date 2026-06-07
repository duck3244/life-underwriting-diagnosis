import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// Node 18 고정: Vite 5.x + @vitejs/plugin-vue 5.x (둘 다 Node 18 지원).
// Vite 7/8 및 plugin-vue 6은 Node 20.19+ 요구 → 사용 금지.
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    // 개발 중 /api 요청을 FastAPI(8000)로 프록시 → CORS/혼합 출처 회피
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
