import { defineConfig } from '@playwright/test'

const origin = 'http://127.0.0.1:8174'

export default defineConfig({
  testDir: './tests',
  use: { baseURL: origin, channel: process.env.BROWSER_CHANNEL },
  webServer: {
    cwd: '..',
    command: 'uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8174',
    url: origin,
  },
})
