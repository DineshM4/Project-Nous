import { readFile } from 'node:fs/promises'
import { expect, test, type Page } from '@playwright/test'
import type { Run } from '../src/searchApi'
import walkthrough from '../../experiments/fixture-context.json' with { type: 'json' }

async function submit(page: Page, query: string): Promise<Run> {
  await page.getByRole('searchbox').fill(query)
  const reply = page.waitForResponse('**/search')
  await page.getByRole('searchbox').press('Enter')
  const response = await reply
  expect(response.status()).toBe(200)
  const run = await response.json()
  await expect(page.locator('.results > .run-query')).toHaveText('“' + query + '”')
  return run
}

async function verifyExport(page: Page, run: Run) {
  const details = page.locator('.results > details:not(.previous, .dropped)')
  await details.locator('summary').click()
  const saved = page.waitForEvent('download')
  await details.getByRole('button', { name: 'Save run JSON' }).click()
  const file = await saved
  expect(file.suggestedFilename()).toBe('nous-' + run.request_id + '.json')
  expect(JSON.parse(await readFile(await file.path(), 'utf8'))).toEqual(run)
  const catalog = await (await page.request.get('/search/catalog')).json()
  expect(catalog).toContainEqual(expect.objectContaining({
    alias: run.config.bundle_id, bundle_id: run.bundle_id, dataset_id: run.dataset_id,
  }))
  await expect(details).toContainText('Request ' + run.request_id)
  await expect(details).toContainText('Dataset ' + run.dataset_id + ' · ' + run.config.bundle_id)
  await expect(details).toContainText('Bundle ' + run.bundle_id)
  for (const [i, hit] of run.results.entries()) {
    const row = page.locator('.hit').nth(i)
    await expect(row).toContainText(hit.document_id + ' · Passage ' + hit.passage_id)
    await expect(row).toContainText('Content SHA-256 ' + hit.content_sha256)
    const loc = hit.locator
    if (loc.kind === 'pdf_page') await expect(row).toContainText('Revision ' + loc.revision + ' · Page ' + loc.value)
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
  await details.locator('summary').click()
}

test.beforeEach(async ({ page }) => {
  await page.goto('/lab')
})

test('compare the real trace at two budgets, then filter by paper and follow a rank change', async ({ page }) => {
  const calls: string[] = []
  page.on('request', req => { if (req.method() === 'POST') calls.push(new URL(req.url()).pathname) })
  const query = walkthrough.query
  const hits = page.locator('.hit')
  await page.getByRole('combobox', { name: 'Corpus' }).selectOption(walkthrough.bundle_id)
  const first = await submit(page, query)
  await expect(hits).toHaveCount(5)
  expect(first.context.supplied_ids).toHaveLength(5)
  const source = hits.first().getByRole('link', { name: /Open PDF at page 2/ })
  await source.focus()
  const opened = page.waitForEvent('popup')
  await page.keyboard.press('Enter')
  const pdf = await opened
  await expect(pdf).toHaveURL(/\/tests\/fixtures\/corpus\/synthetic\.pdf#page=2$/)
  await pdf.close()

  await verifyExport(page, first)
  expect(first.config).toMatchObject(walkthrough)
  expect(first.context.used_bytes).toBe(749)
  const cap = first.context.decisions[0].trial_bytes!
  expect(cap).toBe(165)
  await page.getByLabel('Byte budget').fill(String(cap))
  await expect(page.getByText('Previous run', { exact: false })).toHaveCount(0)
  const next = await submit(page, query)
  await expect(page.getByText(/Previous run · 3200 bytes/)).toBeVisible()
  await verifyExport(page, next)
  expect(next.bundle_id).toBe(first.bundle_id)
  expect(next.results).toEqual(first.results)
  expect(next.context.supplied_ids).toEqual([first.results[0].passage_id])
  for (const [i, decision] of next.context.decisions.entries()) {
    const row = hits.nth(i)
    await expect(row).toHaveAttribute('data-passage-id', decision.passage_id)
    await expect(row.locator('.hit-head span')).toHaveText(decision.decision === 'supplied' ? 'Selected' : 'Omitted')
    await expect(row).toContainText('Score ' + next.results[i].score)
    await expect(row).toContainText(decision.trial_bytes + ' bytes if added')
    if (i) await expect(row).toContainText('Rank unchanged · Selected → Omitted')
  }

  await page.getByRole('button', { name: 'Research Explorer' }).click()
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption('synthetic-alpha-v1')
  await page.getByLabel('Top k').fill('2')
  const filtered = await submit(page, query)
  expect(filtered.config.document_ids).toEqual(['synthetic-alpha-v1'])
  await expect(hits).toHaveCount(2)
  expect(filtered.results.every(h => h.document_id === 'synthetic-alpha-v1')).toBe(true)
  expect(filtered.results[0].passage_id).toBe(first.results[2].passage_id)
  await expect(hits.first()).toContainText('Rank 3 → 1')
  await expect(page.getByText('3 left the ranking')).toBeVisible()
  expect(calls).toEqual(['/search', '/search', '/search'])
  await page.setViewportSize({ width: 390, height: 844 })
  await hits.first().getByText('Source details').click()
  await expect(hits.first().locator('blockquote')).toHaveText(filtered.results[0].text)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.getByRole('link', { name: 'Comparison matrix' }).click()
  await expect(page.getByRole('checkbox')).toHaveCount(3)
  await page.getByRole('link', { name: 'Retrieval Lab' }).click()
  await expect(page.getByRole('searchbox')).toBeVisible()
})

test('distinguish no hits, empty context, and a failed rerun', async ({ page }) => {
  await submit(page, 'zzzeroxtest')
  await expect(page.getByText(/No matching passages/)).toBeVisible()
  await page.getByLabel('Byte budget').fill('13')
  await submit(page, 'inference')
  await expect(page.getByText(/No passages selected/)).toBeVisible()
  await page.route('**/search', route => route.fulfill({
    status: 503, json: { error: { code: 'service_unavailable', request_id: 'retry-id' } },
  }))
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toContainText('retry-id')
  await expect(page.getByRole('alert')).toContainText('last successful run')
  await expect(page.getByText(/No passages selected/)).toBeVisible()
})

test('retry when there are no available indexes', async ({ page }) => {
  await expect(page.getByRole('searchbox')).toBeVisible()
  await page.route('**/search/catalog', route => route.fulfill({ json: [] }), { times: 1 })
  await page.reload()
  await expect(page.getByRole('alert')).toContainText('No search indexes are ready')
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByRole('searchbox')).toBeVisible()
})

test('late responses cannot replace the most recent successful run', async ({ page }) => {
  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })
  await page.route('**/search', async route => {
    const response = await route.fetch()
    await held
    await route.fulfill({ response })
  }, { times: 1 })
  const requested = page.waitForRequest('**/search')
  await page.getByRole('searchbox').fill('inference')
  await page.getByRole('searchbox').press('Enter')
  await requested
  await submit(page, 'training')
  release()
  await page.unrouteAll({ behavior: 'wait' })
  await expect(page.locator('.run-query')).toHaveText('“training”')
  await expect(page.getByRole('alert')).toHaveCount(0)
})

for (const fault of ['source', 'decision', 'membership', 'envelope', 'bundle', 'omitted trial size']) {
  test('reject a mismatched ' + fault, async ({ page }) => {
    if (fault === 'omitted trial size') await page.getByLabel('Byte budget').fill('13')
    await page.route('**/search', async route => {
      const data = await (await route.fetch()).json()
      if (fault === 'omitted trial size') data.context.decisions[0].trial_bytes += 1
      if (fault === 'source') data.results[0].locator.source_link = 'https://example.org/wrong.pdf#page=1'
      if (fault === 'decision') data.context.decisions[0].passage_id = 'other'
      if (fault === 'membership') data.context.supplied_ids = []
      if (fault === 'envelope') data.context.serialized = data.context.serialized.replace('blocks', 'broken')
      if (fault === 'bundle') data.bundle_id = '0'.repeat(64)
      await route.fulfill({ json: data })
    })
    await page.getByRole('searchbox').fill('inference')
    await page.getByRole('searchbox').press('Enter')
    await expect(page.getByRole('alert')).toContainText('did not match')
    await expect(page.locator('.hit')).toHaveCount(0)
  })
}


test('mode controls follow the catalog and reject a forged fusion contribution', async ({ page }) => {
  // Exercise the UI contract without requiring the optional model in the browser test profile.
  await page.route('**/search/catalog', async route => {
    const entries = await (await route.fetch()).json()
    const fixture = entries.find((b: { alias: string }) => b.alias === 'fixture')
    await route.fulfill({ json: [fixture, { ...fixture, alias: 'vector', dense_backends: ['numpy'], modes: ['lexical', 'dense', 'hybrid'] }] })
  })
  let corrupt = false
  await page.route('**/search', async route => {
    const body = route.request().postDataJSON()
    const response = await route.fetch({ postData: {
      bundle_id: 'fixture', query: body.query, k: body.k, context_bytes: body.context_bytes,
    } })
    const run = await response.json()
    run.config = body
    run.encoder = { model: 'synthetic', revision: 'test', snapshot_sha256: '1'.repeat(64), max_wordpieces: 256 }
    run.timings_ms.encoding = 3
    run.timings_ms.dense = 1
    const list = run.branches.lexical
    for (const hit of list) hit.contribution = 1 / (body.rrf_constant + hit.rank)
    run.branches.dense = structuredClone(list)
    for (const hit of run.results) hit.score = 2 / (body.rrf_constant + hit.rank)
    if (corrupt) run.branches.dense[0].contribution += 1
    await route.fulfill({ json: run })
  })
  await page.reload()
  const mode = page.getByRole('combobox', { name: 'Mode' })
  await expect(mode).toHaveCount(0)
  await page.getByRole('combobox', { name: 'Corpus' }).selectOption('vector')
  await mode.selectOption('hybrid')
  await page.getByLabel('Depth').fill('12')
  await page.getByLabel('RRF constant').fill('40')
  const run = await submit(page, 'inference')
  expect(run.config).toMatchObject({ mode: 'hybrid', component_depth: 12, rrf_constant: 40, dense_backend: 'numpy' })
  await expect(page.locator('.components').first()).toContainText('Cosine #1')
  await expect(page.locator('.components').first()).toContainText('RRF +0.024390')
  corrupt = true
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toContainText('did not match')
  await mode.selectOption('dense')
  await expect(page.getByLabel('Depth')).toHaveCount(0)
})

test('select live Qdrant exact, default search and NumPy', async ({ page }) => {
  test.skip(process.env.NOUS_QDRANT_TEST !== '1', 'requires the verified local service')
  test.setTimeout(90000)
  await page.getByRole('combobox', { name: 'Corpus' }).selectOption('scifact-dense')
  await page.getByRole('combobox', { name: 'Mode' }).selectOption('dense')
  const engine = page.getByRole('combobox', { name: 'Dense backend' })
  await expect(engine).toHaveValue('numpy')
  for (const backend of ['qdrant-exact', 'qdrant', 'numpy']) {
    await engine.selectOption(backend)
    const run = await submit(page, 'How does sleep affect recovery from infection?')
    await verifyExport(page, run)
    expect(run.config.dense_backend).toBe(backend)
    if (backend === 'numpy') expect(run.qdrant).toBeNull()
    else expect(run.qdrant).toMatchObject(backend === 'qdrant' ?
      { exact: false, ef: 64 } : { exact: true, ef: null })
    await expect(page.getByRole('alert')).toHaveCount(0)
  }
})

test('run the offline MiniLM modes against the local fixture when installed', async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  const dense = catalog.find((b: { alias: string }) => b.alias === 'fixture-dense')
  test.skip(!dense?.modes.includes('hybrid'), 'Requires the optional MiniLM fixture and model profile')
  await page.getByRole('combobox', { name: 'Corpus' }).selectOption('fixture-dense')
  const mode = page.getByRole('combobox', { name: 'Mode' })
  await mode.selectOption('dense')
  const query = 'Which method finds passages before writing an answer?'
  const exact = await submit(page, query)
  expect(exact.encoder?.model).toBe('sentence-transformers/all-MiniLM-L6-v2')
  await mode.selectOption('hybrid')
  const hybrid = await submit(page, query)
  await verifyExport(page, hybrid)
  expect(hybrid.branches.dense?.slice(0, 5).map(h => h.passage_id)).toEqual(exact.results.map(h => h.passage_id))
  await expect(page.locator('.components').first()).toContainText('RRF +')
})
