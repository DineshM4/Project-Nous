import { defineConfig } from '@playwright/test'

const origin = 'http://127.0.0.1:8174'

export default defineConfig({
  testDir: './tests',
  use: { baseURL: origin, channel: process.env.BROWSER_CHANNEL },
  webServer: [{
    cwd: '..',
    command: 'uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8174 --no-access-log',
    url: origin,
  }, ...(process.env.NOUS_PRIVATE_TEST === '1' ? [{
    cwd: '..',
    command: 'uv run --locked python -m frontend.tests.library_server',
    url: 'http://127.0.0.1:8175',
  }] : [])],
})
