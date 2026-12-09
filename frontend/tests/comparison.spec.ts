import { expect, test } from '@playwright/test'
import complete from '../../tests/fixtures/comparisons/complete.json' with { type: 'json' }
import abstention from '../../tests/fixtures/comparisons/abstention.json' with { type: 'json' }
import failure from '../../tests/fixtures/comparisons/error.json' with { type: 'json' }

test('compare two and three indexed papers and clear results when selection changes', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByText('Fixture example')).toBeVisible()
  const run = page.getByRole('button', { name: 'Compare papers' })
  const boxes = page.getByRole('checkbox')
  await expect(boxes).toHaveCount(3)
  await boxes.nth(1).uncheck()
  await expect(run).toBeDisabled()
  await boxes.nth(1).check()
  await run.click()
  await expect(page.getByRole('cell')).toHaveCount(8)
  for (const cell of complete.cells) await expect(page.getByRole('cell', { name: cell.claim, exact: true })).toBeVisible()
  await boxes.nth(2).check()
  await expect(page.getByRole('table')).toHaveCount(0)
  await run.click()
  await expect(page.getByRole('cell')).toHaveCount(12)
  await expect(page.getByRole('cell', { name: 'The generator reads the selected passage as plain text.' })).toBeVisible()
  await page.setViewportSize({ width: 390, height: 844 })
  await expect(page.getByRole('region', { name: 'Comparison matrix', exact: true }).first()).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('a slow run clears the prior result, then a failed response shows only its error', async ({ page }) => {
  await page.goto('/')
  const run = page.getByRole('button', { name: 'Compare papers' })
  await page.route('**/comparisons', route => route.fulfill({ json: abstention }))
  await run.click()
  await expect(page.getByRole('cell')).toHaveCount(8)
  await expect(page.getByText('Insufficient evidence', { exact: true })).toBeVisible()
  let release!: () => void
  const wait = new Promise<void>(resolve => { release = resolve })
  await page.route('**/comparisons', async route => {
    await wait
    await route.fulfill({ status: 502, json: failure })
  })
  await run.click()
  await expect(page.getByRole('status').filter({ hasText: 'Comparing the selected papers' })).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
  release()
  await expect(page.getByRole('alert')).toContainText(failure.error.request_id)
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('changing selection during a request discards its late response', async ({ page }) => {
  await page.goto('/')
  let release!: () => void
  const wait = new Promise<void>(resolve => { release = resolve })
  await page.route('**/comparisons', async route => {
    await wait
    await route.fulfill({ json: complete })
  })
  const requested = page.waitForRequest('**/comparisons')
  await page.getByRole('button', { name: 'Compare papers' }).click()
  await requested
  await page.getByRole('checkbox').nth(2).check()
  release()
  await expect(page.getByText('3 selected')).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
  await page.unrouteAll({ behavior: 'wait' })
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('a successful HTTP status with a duplicate dimension cannot render a partial grid', async ({ page }) => {
  await page.goto('/')
  const cells = [...complete.cells]
  cells[1] = cells[0]
  await page.route('**/comparisons', route => route.fulfill({ json: { ...complete, cells } }))
  await page.getByRole('button', { name: 'Compare papers' }).click()
  await expect(page.getByRole('alert')).toContainText('complete matrix')
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('the built screen refreshes and loads its assets and comparison from one origin', async ({ page }) => {
  const loaded = new Map<string, { status: number; type: string }>()
  page.on('response', res => loaded.set(res.url(), { status: res.status(), type: res.headers()['content-type'] ?? '' }))
  await page.goto('/')
  await expect(page.getByRole('checkbox')).toHaveCount(3)
  const script = await page.locator('script[type="module"][src]').getAttribute('src')
  const css = await page.locator('link[rel="stylesheet"]').first().getAttribute('href')
  expect(script).toMatch(/^\/assets\/.+\.js$/)
  expect(css).toMatch(/^\/assets\/.+\.css$/)
  const assets = [[script!, 'javascript'], [css!, 'text/css']]
  for (const [path, type] of assets) {
    const resource = loaded.get(new URL(path, page.url()).href)
    expect(resource?.status).toBe(200)
    expect(resource?.type).toContain(type)
  }
  for (const url of loaded.keys()) expect(new URL(url).origin).toBe(new URL(page.url()).origin)
  loaded.clear()
  const document = await page.reload()
  expect(document?.ok()).toBe(true)
  await expect(page.getByRole('checkbox')).toHaveCount(3)
  for (const [path] of assets) {
    expect([200, 304]).toContain(loaded.get(new URL(path, page.url()).href)?.status)
  }
  const reply = page.waitForResponse(res => new URL(res.url()).pathname === '/comparisons')
  await page.getByRole('button', { name: 'Compare papers' }).click()
  const response = await reply
  expect(await response.json()).toEqual(complete)
  await expect(page.getByRole('cell')).toHaveCount(8)
  for (const path of ['/papers', '/comparisons']) {
    const resource = loaded.get(new URL(path, page.url()).href)
    expect(resource?.status).toBe(200)
    expect(resource?.type).toContain('application/json')
  }
  for (const url of loaded.keys()) expect(new URL(url).origin).toBe(new URL(page.url()).origin)
  expect((await page.request.get('/assets/missing.js')).status()).toBe(404)
})

test('a provider timeout clears the matrix and leaves the comparison available to retry', async ({ page }) => {
  await page.goto('/')
  const run = page.getByRole('button', { name: 'Compare papers' })
  await run.click()
  await expect(page.getByRole('cell')).toHaveCount(8)
  await page.route('**/comparisons', route => route.fulfill({
    status: 504, json: { schema_version: 1, error: { code: 'provider_timeout', request_id: 'timeout-check' } },
  }), { times: 1 })
  await run.click()
  await expect(page.getByRole('alert')).toContainText('The comparison timed out.')
  await expect(page.getByRole('alert')).toContainText('timeout-check')
  await expect(page.getByRole('table')).toHaveCount(0)
  await run.click()
  await expect(page.getByRole('cell')).toHaveCount(8)
})
