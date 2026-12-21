import { defineConfig } from '@playwright/test'

const lean = process.env.NOUS_LEAN === '1'
const origin = 'http://127.0.0.1:8174'

export default defineConfig({
  testDir: './tests',
  forbidOnly: lean,
  grepInvert: lean ? /@optional/ : undefined,
  workers: lean ? 1 : undefined,
  use: { baseURL: origin, channel: process.env.BROWSER_CHANNEL ?? (lean ? 'chromium' : undefined) },
  webServer: [{
    cwd: '..',
    command: lean
      ? '.venv/bin/python -m frontend.tests.library_server'
      : 'uv run --locked uvicorn backend.app:app --host 127.0.0.1 --port 8174 --no-access-log',
    url: origin,
    gracefulShutdown: lean ? { signal: 'SIGINT', timeout: 5000 } : undefined,
  }, ...(!lean && process.env.NOUS_PRIVATE_TEST === '1' ? [{
    cwd: '..',
    command: 'uv run --locked python -m frontend.tests.library_server',
    url: 'http://127.0.0.1:8175',
    gracefulShutdown: { signal: 'SIGINT' as const, timeout: 5000 },
  }] : [])],
})
