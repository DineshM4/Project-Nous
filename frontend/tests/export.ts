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
  await expect(details).toContainText('Request ' + run.request_id)
  await expect(details).toContainText('Dataset ' + run.dataset_id + ' · ' + run.config.bundle_alias)
  await expect(details).toContainText('Bundle ' + run.bundle_id)
  for (const [i, hit] of run.results.entries()) {
    const row = page.locator('.hit').nth(i)
    await expect(row).toContainText(hit.document_id + ' · Passage ' + hit.passage_id)
    await expect(row).toContainText('Content SHA-256 ' + hit.content_sha256)
    const loc = hit.locator
    if (loc.kind === 'pdf_page') await expect(row).toContainText('Revision ' + loc.revision + ' · Page ' + loc.value)
    else if (loc.kind === 'pdf_slices') await expect(row).toContainText('Revision ' + loc.revision)
    else if (loc.release) await expect(row).toContainText('Record ' + loc.record_id + ' · Release ' + loc.release)
  }
  if (run.encoder) await expect(details).toContainText(run.encoder.model + ' · ' + run.encoder.revision)
  if (run.qdrant) await expect(details).toContainText('Collection ' + run.qdrant.collection)
  await expect(details).toContainText(
    'Retrieval ' + run.retrieval_ms.toFixed(2) + ' ms · Packing ' + run.packing_ms.toFixed(2) + ' ms',
  )
  for (const [stage, ms] of Object.entries(run.timings_ms)) {
    await expect(details).toContainText(stage + ' ' + ms.toFixed(2) + ' ms')
  }
  expect(Object.values(run.timings_ms).reduce((sum, ms) => sum + ms, 0)).toBeLessThanOrEqual(run.retrieval_ms)
  await details.locator(':scope > summary').click()
}
