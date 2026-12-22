import { defineConfig } from '@playwright/test'

const origin = 'http://127.0.0.1:8174'

export default defineConfig({
  testDir: './tests',
  use: { baseURL: origin, channel: process.env.BROWSER_CHANNEL ?? 'chrome' },
  webServer: [{
    cwd: '..',
    command: '.venv/bin/python -m frontend.tests.library_server',
    url: origin,
    gracefulShutdown: { signal: 'SIGINT', timeout: 5000 },
  }, ...(process.env.NOUS_PRIVATE_TEST === '1' ? [{
    cwd: '..',
    command: '.venv/bin/python -m frontend.tests.library_server --empty',
    url: 'http://127.0.0.1:8175',
    gracefulShutdown: { signal: 'SIGINT' as const, timeout: 5000 },
  }] : [])],
})
