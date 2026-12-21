import { test, expect } from '@playwright/test'

test('inspect paired SciFact ranks locally and reject mismatched judgments', async ({ page }) => {
  const summary = (mode: string, changed = false) => ({
    name: mode + '.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify({
      version: 1, dataset: 'beir-scifact', historical: false, split: 'train', mode, rerank: false,
      encoder: 'MiniLM', pool: 20, bundle_id: '1'.repeat(64), manifest_sha256: '2'.repeat(64),
      latency: { count: 300, p50_ms: 15, p95_ms: 20 },
      metrics: { queries: 100, positive_pairs: 100, failed: 0, empty: 0, underfilled: 0,
        'recall@10': mode === 'dense' ? 0 : 1, 'ndcg@10': mode === 'dense' ? 0 : 1, 'rr@10': mode === 'dense' ? 0 : 1 },
      trace: Array.from({ length: 100 }, (_, i) => ({
        qid: String(i), positive: [changed ? '12' : '11'],
        ranking: [mode === 'dense' ? '10' : '11', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
        hits: mode === 'dense' ? [] : [1], ndcg: mode === 'dense' ? 0 : 1, recall: mode === 'dense' ? 0 : 1,
      })),
    })),
  })
  const posts: string[] = []
  page.on('request', r => { if (r.method() === 'POST') posts.push(r.url()) })
  await page.goto('/')
  await page.getByText('Compare saved SciFact reports').click()
  const files = page.getByLabel('SciFact summaries')
  await files.setInputFiles([summary('dense'), summary('hybrid')])
  await expect(page.locator('.reports')).toContainText('100 wins')
  await page.getByLabel('Trace query').selectOption('30')
  await expect(page.locator('.reports article').first()).toContainText('No judged hit')
  await expect(page.locator('.reports article').last()).toContainText('Relevant at #1')
  await files.setInputFiles([summary('dense', true), summary('hybrid')])
  await expect(page.locator('.reports [role=alert]')).toContainText('compatible')
  await expect(page.locator('.reports article')).toHaveCount(0)
  expect(posts).toEqual([])
})

test('open real independently checked v3 exports', { tag: '@optional' }, async ({ page }) => {
  const dir = process.env.NOUS_SCIFACT_SUMMARIES
  test.skip(!dir, 'requires local dense and hybrid summaries')
  await page.goto('/')
  await page.getByText('Compare saved SciFact reports').click()
  await page.getByLabel('SciFact summaries').setInputFiles([dir + '/dense.json', dir + '/hybrid.json'])
  await expect(page.locator('.reports article')).toHaveCount(2)
  await expect(page.locator('.reports')).toContainText('100 queries')
  await page.setViewportSize({ width: 320, height: 760 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})
