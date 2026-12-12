import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    proxy: {
      '/tests/fixtures/': 'http://127.0.0.1:8000',
      '/search': 'http://127.0.0.1:8000',
      '/papers': 'http://127.0.0.1:8000',
      '/comparisons': 'http://127.0.0.1:8000',
    },
  },
})
