import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    proxy: {
      '/papers': 'http://127.0.0.1:8000',
      '/comparisons': 'http://127.0.0.1:8000',
    },
  },
})
