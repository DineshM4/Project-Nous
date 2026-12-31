import { readFile } from 'node:fs/promises'
import { expect, type Page } from '@playwright/test'
import type { Run } from '../src/api/search'

export async function verifyExport(page: Page, run: Run) {
  const details = page.locator('.results > details.run-details')
  await details.locator(':scope > summary').click()
  const saved = page.waitForEvent('download')
  await details.getByRole('button', { name: 'Save run JSON' }).click()
  const file = await saved
  expect(file.suggestedFilename()).toBe('nous-' + run.request_id + '.json')
  const safe = JSON.parse(await readFile(await file.path(), 'utf8'))
  expect(safe).toMatchObject({ request_id: run.request_id, ranked: run.results.length })
  expect(safe.settings).not.toHaveProperty('query')
  expect(safe.settings).not.toHaveProperty('document_ids')
  if (run.rewrite.applied) {
    for (const text of [run.config.query, run.rewrite.effective_query, run.rewrite.signature!]) {
      expect(JSON.stringify(safe)).not.toContain(text)
    }
  }
  expect(safe).not.toHaveProperty('context')
  expect(safe).not.toHaveProperty('results')
  await details.getByText('Include private text…').click()
  const full = page.waitForEvent('download')
  await details.getByRole('button', { name: 'Save full text JSON' }).click()
  expect(JSON.parse(await readFile(await (await full).path(), 'utf8'))).toEqual(run)
  const catalog = await (await page.request.get(new URL('/search/catalog', page.url()).href)).json()
  expect(catalog).toContainEqual(expect.objectContaining({
    bundle_alias: run.config.bundle_alias, bundle_id: run.bundle_id, dataset_id: run.dataset_id,
  }))
  // Check all result text, including the contents of collapsed panels.
  const text = await page.locator('.results').textContent()
  expect(text).not.toMatch(/Evidence mapping|SHA-256|[a-f0-9]{32}/i)
  for (const value of [run.request_id, run.bundle_id, run.dataset_id, run.context.counter_revision,
    run.qdrant?.collection, run.encoder?.revision, run.reranker?.revision,
    ...run.results.flatMap(h => [h.passage_id, h.content_sha256]),
    ...run.context.evidence.flatMap(e => [e.id, e.extraction_id])]) {
    if (value) expect(text).not.toContain(value)
  }
  await expect(details).toContainText(
    'Retrieval ' + run.retrieval_ms.toFixed(2) + ' ms · Packing ' + run.packing_ms.toFixed(2) + ' ms',
  )
  for (const [stage, ms] of Object.entries(run.timings_ms)) {
    await expect(details).toContainText(stage + ' ' + ms.toFixed(2) + ' ms')
  }
  expect(Object.values(run.timings_ms).reduce((sum, ms) => sum + ms, 0)).toBeLessThanOrEqual(run.retrieval_ms)
  await details.locator(':scope > summary').click()
}
