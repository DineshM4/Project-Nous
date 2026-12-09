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
