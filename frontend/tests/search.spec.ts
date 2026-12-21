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
  expect(safe).not.toHaveProperty('context')
  expect(safe).not.toHaveProperty('results')
  await details.getByText('Include private text…').click()
  const full = page.waitForEvent('download')
  await details.getByRole('button', { name: 'Save full text JSON' }).click()
  expect(JSON.parse(await readFile(await (await full).path(), 'utf8'))).toEqual(run)
  const catalog = await (await page.request.get('/search/catalog')).json()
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

test.beforeEach(async ({ page }) => {
  await page.goto('/')
})

test('compare the real trace at two budgets, then filter by paper and follow a rank change', async ({ page }) => {
  const calls: string[] = []
  page.on('request', req => { if (req.method() === 'POST') calls.push(new URL(req.url()).pathname) })
  const query = walkthrough.query
  const hits = page.locator('.hit')
  await page.getByRole('combobox', { name: 'Collection' }).selectOption(walkthrough.bundle_alias)
  const first = await submit(page, query)
  await expect(hits).toHaveCount(5)
  expect(first.context.supplied_ids).toHaveLength(5)
  await expect(hits.nth(2)).toContainText('Alpha retrieves passages of one hundred words.')
  await expect(hits.nth(2)).toContainText('Supplied in block [3]')
  await page.getByText('Supplied evidence · 5 blocks').click()
  await expect(page.locator('.evidence article')).toHaveCount(5)
  await expect(page.locator('.evidence article').first()).toContainText(first.results[0].text)
  const source = hits.first().getByRole('link', { name: /Open PDF at page 2/ })
  await source.focus()
  const opened = page.waitForEvent('popup')
  await page.keyboard.press('Enter')
  const pdf = await opened
  await expect(pdf).toHaveURL(/\/tests\/fixtures\/corpus\/synthetic\.pdf#page=2$/)
  await pdf.close()

  await verifyExport(page, first)
  expect(first.config).toMatchObject(walkthrough)
  // The lean server uses the same synthetic counter as the backend unit tests.
  const lean = process.env.NOUS_LEAN === '1'
  expect(first.context.used_tokens).toBe(lean ? 136 : 372)
  const cap = first.context.decisions[0].attempts[0].trial_tokens!
  expect(cap).toBe(lean ? 36 : 83)
  await page.getByLabel('Token budget').fill(String(cap))
  await expect(page.locator('.results .previous')).toHaveCount(0)
  const next = await submit(page, query)
  await expect(page.getByText(/Previous run · 1024 tokens/)).toBeVisible()
  await page.locator('.previous > summary').click()
  await expect(page.locator('.previous')).toContainText('Same build only')
  await page.locator('.previous > summary').click()
  await expect(hits.nth(2)).toContainText('Packing · core · over budget')
  if (!lean) await expect(hits.nth(2)).toContainText('155 tokens if added')
  await expect(page.locator('.results > .run-details')).toContainText('Final #3 · Omitted')
  await expect(page.locator('.dropped')).toHaveCount(0)
  await verifyExport(page, next)
  expect(next.bundle_id).toBe(first.bundle_id)
  expect(next.results).toEqual(first.results)
  expect(next.context.supplied_ids).toEqual([first.results[0].passage_id])
  for (const [i, decision] of next.context.decisions.entries()) {
    const row = hits.nth(i)
    await expect(row).toHaveAttribute('data-passage-id', decision.passage_id)
    await expect(row.locator('.hit-head span')).toHaveText(decision.decision === 'supplied' ? 'Selected' : 'Omitted')
    await expect(row.locator('.hit-head code')).toHaveAttribute('title', 'Score ' + next.results[i].score)
    await expect(row).toContainText(decision.attempts[0].trial_tokens + ' tokens if added')
    if (i) await expect(row).toContainText('Rank unchanged · Selected → Omitted')
  }

  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption('synthetic-alpha-v1')
  await page.getByLabel('Top k').fill('2')
  const filtered = await submit(page, query)
  expect(filtered.config.document_ids).toEqual(['synthetic-alpha-v1'])
  await expect(hits).toHaveCount(2)
  expect(filtered.results.every(h => h.document_id === 'synthetic-alpha-v1')).toBe(true)
  expect(filtered.results[0].passage_id).toBe(first.results[2].passage_id)
  await expect(hits.first()).toContainText('Rank 3 → 1')
  await page.getByText('3 left the ranking').click()
  await expect(page.locator('.dropped')).toContainText('Absent from current candidate lists')
  await expect(page.locator('.dropped')).not.toContainText('after fusion')
  const alpha = hits.first().getByRole('link', { name: /Open PDF at page 1/ })
  const alphaPath = '/tests/fixtures/search/synthetic-alpha-v1.pdf#page=1'
  await expect(alpha).toHaveAttribute('href', alphaPath)
  const sourceResponse = await page.request.get(alphaPath)
  expect(sourceResponse.ok()).toBe(true)
  expect(sourceResponse.headers()['content-type']).toBe('application/pdf')
  expect(calls).toEqual(['/search', '/search', '/search'])
  await page.setViewportSize({ width: 390, height: 844 })
  await hits.first().getByText('Source details').click()
  await expect(hits.first().locator('blockquote')).toHaveText(filtered.results[0].text)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Retrieval Lab' })).toBeVisible()
  await expect(page.getByRole('searchbox')).toBeVisible()
})

test('distinguish no hits, empty context, and a failed rerun', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await submit(page, 'zzzeroxtest')
  await expect(page.getByText(/No matching passages/)).toBeVisible()
  await page.getByLabel('Token budget').fill('13')
  await submit(page, 'inference')
  await expect(page.getByText(/No passages selected/)).toBeVisible()
  await page.route('**/search', route => route.fulfill({
    status: 503, json: { error: { code: 'service_unavailable', request_id: 'retry-id' } },
  }))
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toBeInViewport()
  await expect(page.getByRole('alert')).toContainText('retry-id')
  await expect(page.getByRole('alert')).toContainText('last successful run')
  await expect(page.getByText(/No passages selected/)).toBeVisible()
  const query = page.getByRole('searchbox')
  await query.click()
  await query.press('x')
  await expect(page.getByRole('alert')).toHaveCount(0)
  await expect(query).toBeFocused()
  await query.press('y')
  await expect(query).toHaveValue(/xy/)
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

for (const fault of ['source', 'citation revision', 'decision', 'membership', 'envelope', 'bundle', 'alias', 'candidate', 'omitted trial size']) {
  test('reject a mismatched ' + fault, async ({ page }) => {
    if (fault === 'omitted trial size') await page.getByLabel('Token budget').fill('13')
    await page.route('**/search', async route => {
      const data = await (await route.fetch()).json()
      if (fault === 'omitted trial size') data.context.decisions[0].attempts[0].trial_tokens = 1
      if (fault === 'citation revision') data.context.evidence[0].revision = 'wrong'
      if (fault === 'source') data.results[0].locator.source_link = 'https://example.org/wrong.pdf#page=1'
      if (fault === 'decision') data.context.decisions[0].passage_id = 'other'
      if (fault === 'membership') data.context.supplied_ids = []
      if (fault === 'envelope') data.context.serialized = data.context.serialized.replace('blocks', 'broken')
      if (fault === 'alias') data.config.bundle_alias = 'wrong'
      if (fault === 'candidate') data.branches.lexical[0].passage_id = 'other'
      if (fault === 'bundle') data.bundle_id = '0'.repeat(64)
      await route.fulfill({ json: data })
    })
    await page.getByRole('searchbox').fill('inference')
    await page.getByRole('searchbox').press('Enter')
    await expect(page.getByRole('alert')).toContainText('did not match')
    await expect(page.locator('.hit')).toHaveCount(0)
  })
}


test('mode controls follow the catalog and reject a missing fusion contribution', async ({ page }) => {
  // Exercise the UI contract without requiring the optional model in the browser test profile.
  await page.route('**/search/catalog', async route => {
    const entries = await (await route.fetch()).json()
    const fixture = entries.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture')
    await route.fulfill({ json: [{ ...fixture, dense_backends: ['numpy'], modes: ['lexical', 'dense', 'hybrid'] }] })
  })
  let corrupt = false
  await page.route('**/search', async route => {
    const body = route.request().postDataJSON()
    const response = await route.fetch({ postData: {
      bundle_alias: 'fixture', query: body.query, k: body.k, context_tokens: body.context_tokens,
    } })
    const run = await response.json()
    run.config = body
    run.encoder = { model: 'synthetic', revision: 'test', snapshot_sha256: '1'.repeat(64), max_wordpieces: 256 }
    run.timings_ms.encoding = 3
    run.timings_ms.dense = 1
    const list = run.branches.lexical
    for (const hit of list) hit.contribution = 0.02439
    run.branches.dense = structuredClone(list)
    if (corrupt) run.branches.dense[0].contribution = null
    await route.fulfill({ json: run })
  })
  await page.reload()
  const mode = page.getByRole('combobox', { name: 'Retrieval mode' })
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

test('attribute a candidate outside the fused cutoff without a packing decision', async ({ page }) => {
  const entries = await (await page.request.get('/search/catalog')).json()
  const fixture = entries.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture')
  await page.route('**/search/catalog', route => route.fulfill({ json: [
    { ...fixture, dense_backends: ['numpy'], modes: ['lexical', 'dense', 'hybrid'] },
  ] }))
  const baseline = await (await page.request.post('/search', { data: walkthrough })).json() as Run
  const alpha = baseline.results[2]
  await page.route('**/search', async route => {
    const body = route.request().postDataJSON()
    const run = await (await route.fetch({ postData: {
      bundle_alias: 'fixture', query: body.query, k: body.k, context_tokens: body.context_tokens,
    } })).json()
    // Both synthetic branches agree on the five recorded candidates. Keep the real packing trace for each k.
    const rows = baseline.branches.lexical!.map(h => ({ ...h, contribution: 1 / (body.rrf_constant + h.rank) }))
    run.config = body
    run.branches = { lexical: rows, dense: rows }
    for (const hit of run.results) hit.score = 2 * rows[hit.rank - 1].contribution
    run.encoder = { model: 'synthetic', revision: 'test', snapshot_sha256: '1'.repeat(64), max_wordpieces: 256 }
    await route.fulfill({ json: run })
  })
  await page.reload()
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('hybrid')
  await submit(page, walkthrough.query)
  await page.getByLabel('Top k').fill('2')
  const run = await submit(page, walkthrough.query)
  expect(run.context.decisions.map(d => d.passage_id)).not.toContain(alpha.passage_id)
  const details = page.locator('.results > .run-details')
  await details.locator(':scope > summary').click()
  await expect(details).toContainText('5 distinct passages')
  await expect(details).toContainText('RRF adds 1 / (60 + rank)')
  await details.getByText('BM25 candidates · 5').click()
  await expect(details.locator('small').filter({ hasText: alpha.passage_id }).first()).toContainText('Below top 2 after fusion')
  await expect(page.locator('.hit')).toHaveCount(2)
  await expect(page.locator('.hits')).not.toContainText('over budget')
  await page.getByText('3 left the ranking').click()
  await expect(page.locator('.dropped')).toContainText('Previously #3 · Selected → Below top 2 after fusion')
  await expect(page.locator('.dropped')).toContainText(alpha.text)
})

test('local reranking exports the full pool and rejects inconsistent rank changes', { tag: '@optional' }, async ({ page }) => {
  test.skip(process.env.NOUS_RERANK_TEST !== '1', 'requires the pinned MiniLM cross-encoder')
  await page.getByRole('combobox', { name: 'Collection', exact: true }).selectOption('fixture')
  await page.getByLabel('Top k').fill('3')
  await page.getByRole('combobox', { name: 'Reranking' }).selectOption('on')
  const run = await submit(page, walkthrough.query)
  expect(run.reranker!.movements.length).toBeGreaterThan(3)
  expect(run.reranker!.movements.some(m => m.before_rank > 3 && m.after_rank <= 3)).toBeTruthy()
  await expect(page.locator('.hit').first()).toContainText('Logit')
  const details = page.locator('.results > .run-details')
  await expect(details).toContainText('Reranked #4 · below top 3')
  await expect(details).toContainText('Below cutoff')
  await expect(details).not.toContainText('after fusion')
  await verifyExport(page, run)
  await page.route('**/search', async route => {
    run.reranker!.movements[0].displacement++
    await route.fulfill({ json: run })
  })
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toContainText('did not match')
})

test('select live Qdrant exact, default search and NumPy', { tag: '@optional' }, async ({ page }) => {
  test.skip(process.env.NOUS_QDRANT_TEST !== '1', 'requires the verified local service')
  test.setTimeout(90000)
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('scifact')
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('dense')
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

test('run the offline MiniLM modes against the local fixture when installed', { tag: '@optional' }, async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  const dense = catalog.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture')
  test.skip(!dense?.modes.includes('hybrid'), 'Requires the optional MiniLM fixture and model profile')
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('fixture')
  const mode = page.getByRole('combobox', { name: 'Retrieval mode' })
  await mode.selectOption('dense')
  const query = 'Which method finds passages before writing an answer?'
  const exact = await submit(page, query)
  expect(exact.encoder?.model).toBe('sentence-transformers/all-MiniLM-L6-v2')
  await mode.selectOption('hybrid')
  const hybrid = await submit(page, query)
  await verifyExport(page, hybrid)
  expect(hybrid.branches.dense?.slice(0, 5).map(h => h.passage_id)).toEqual(exact.results.map(h => h.passage_id))
  await expect(page.locator('.components').first()).toContainText('RRF +')

  // Real fixture vectors verify the cutoff example beyond the synthetic branch test.
  if (dense.encoder === 'minilm') {
    const wide = await submit(page, walkthrough.query)
    const alpha = wide.results[2]
    expect(alpha.text).toBe('Alpha retrieves passages of one hundred words.')
    await page.getByLabel('Top k').fill('2')
    const narrow = await submit(page, walkthrough.query)
    expect(narrow.branches).toEqual(wide.branches)
    expect(narrow.branches.lexical![2].passage_id).toBe(alpha.passage_id)
    expect(narrow.branches.dense![4].passage_id).toBe(alpha.passage_id)
    await expect(page.locator('.dropped')).toContainText('Previously #3 · Selected → Below top 2 after fusion')
    await expect(page.locator('.dropped')).toContainText(alpha.text)
  }
})

test('keyboard guide, collection coverage and example search fit a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 })
  await page.keyboard.press('Tab')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog')).toBeVisible()
  await expect(page.getByRole('dialog')).toContainText('same build')
  await expect(page.getByRole('dialog')).toContainText('100 passages')
  await page.keyboard.press('Escape')
  for (const name of ['Library', 'Explore', 'Lab']) {
    await page.keyboard.press('Tab')
    await expect(page.getByRole('button', { name, exact: true })).toBeFocused()
  }
  await expect(page.getByRole('searchbox')).toBeVisible()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('searchbox')).toBeFocused()
  await expect(page.getByText('20 passages from 3 synthetic PDFs')).toBeVisible()
  const example = page.getByRole('button', { name: walkthrough.query })
  await example.focus()
  await page.keyboard.press('Enter')
  await expect(page.locator('.results > .run-query')).toHaveText('“' + walkthrough.query + '”')
  await expect(page.locator('.results')).toBeFocused()
  await expect(page.locator('.hit').first()).toBeInViewport()
  await page.keyboard.press('Tab')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('button', { name: 'Save run JSON' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('explore approved excerpts and SciFact records separately', { tag: '@optional' }, async ({ page }) => {
  const collection = page.getByRole('combobox', { name: 'Collection', exact: true })
  const entries = await (await page.request.get('/search/catalog')).json()
  const aliases = entries.map((b: { bundle_alias: string }) => b.bundle_alias)
  expect(new Set(aliases).size).toBe(aliases.length)
  test.skip(!aliases.includes('papers') || !aliases.includes('scifact'), 'Requires both research collections')
  await page.setViewportSize({ width: 375, height: 812 })
  await collection.selectOption('papers')
  await expect(page.getByText('57 approved excerpts from 8 papers')).toBeVisible()
  const papers = entries.find((b: { bundle_alias: string }) => b.bundle_alias === 'papers')
  expect(papers.approved_count).toBe(57)
  if (papers.passage_count > 57) await expect(page.getByText('· ' + papers.passage_count + ' passages')).toBeVisible()
  const paper = page.getByRole('combobox', { name: 'Paper', exact: true })
  await paper.selectOption('2112.04426v3')
  const filtered = await submit(page, 'retrofit frozen language model')
  await expect(page.locator('.results-title')).toBeInViewport()
  await verifyExport(page, filtered)
  expect(filtered.results.every(h => h.document_id === '2112.04426v3')).toBe(true)
  const first = page.locator('.hit').first()
  await expect(first.getByRole('link')).toHaveAttribute('href', 'https://arxiv.org/pdf/2112.04426v3#page=4')
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await collection.selectOption('scifact')
  await expect(paper).toHaveCount(0)
  await expect(first).toHaveCount(0)
  await expect(page.getByText('5,183 titles and abstracts only')).toBeVisible()
  const records = await submit(page, 'What influences memory consolidation during sleep?')
  expect(records.config.document_ids).toBeNull()
  await first.getByText(/Open record/).click()
  await expect(first.locator('blockquote')).toHaveText(records.results[0].text)
  await expect(first.getByRole('link')).toHaveCount(0)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('MMR reorders packing without changing matches', { tag: '@optional' }, async ({ page }) => {
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('fixture')
  test.skip(!await page.getByLabel('MMR weight').count(), 'requires fixture vectors')
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('hybrid')
  await page.getByLabel('Token budget').fill('230')
  const baseline = await submit(page, walkthrough.query)
  await page.getByLabel('MMR weight').fill('0.7')
  const diverse = await submit(page, walkthrough.query)
  expect(diverse.results).toEqual(baseline.results)
  expect(diverse.mmr).toHaveLength(5)
  expect(diverse.context.supplied_ids).toEqual(diverse.mmr!.slice(0, 3))
  await verifyExport(page, diverse)
})

test('an approved neighbor fits at the exact cap and disappears one token below', { tag: '@optional' }, async ({ page }) => {
  const entries = await (await page.request.get('/search/catalog')).json()
  test.skip(!entries.some((b: { bundle_alias: string; passage_count: number }) =>
    b.bundle_alias === 'papers' && b.passage_count > 57), 'requires the split approved-paper index')
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('papers')
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption('2403.14403v2')
  await page.getByLabel('Top k').fill('1')
  await page.getByRole('combobox', { name: 'Evidence expansion' }).selectOption('neighbors')
  await page.getByLabel('Token budget').fill('302')
  const wide = await submit(page, 'architecture parameters adaption')
  const [block] = wide.context.evidence
  expect(block.text).toContain('tailored strategies')
  expect(block.text.endsWith(wide.results[0].text)).toBeTruthy()
  expect(block.context_only).toHaveLength(1)
  await page.locator('.evidence > summary').click()
  await expect(page.locator('.evidence article > blockquote')).toHaveText(block.text)
  await expect(page.locator('.evidence article > div blockquote')).toHaveText(wide.results[0].text)
  await page.getByLabel('Token budget').fill('301')
  const tight = await submit(page, wide.config.query)
  expect(tight.results).toEqual(wide.results)
  expect(tight.context.evidence[0].text).toBe(tight.results[0].text)
  expect(tight.context.decisions[0].attempts).toContainEqual(expect.objectContaining({
    proposal: 'previous', reason: 'over_budget', trial_tokens: 302,
  }))
})

test('open a private synthetic source and clear stale results after a rebuild', { tag: '@optional' }, async ({ page }) => {
  const key = process.env.NOUS_PRIVATE_FIXTURE
  test.skip(!key, 'Requires the synthetic PDF built as a private collection')
  const select = page.getByRole('combobox', { name: 'Collection' })
  await select.selectOption('u_' + key)
  const run = await submit(page, 'retrieval timing')
  await verifyExport(page, run)
  const source = await page.getByRole('link', { name: /Open private PDF/ }).first().getAttribute('href')
  expect(source).toContain('/collections/' + key + '/documents/' + run.results[0].document_id + '/source')
  const pdf = await page.request.get(source!)
  expect(pdf.headers()['content-type']).toBe('application/pdf')
  await page.route('**/search', route => route.fulfill({
    status: 409, json: { error: { code: 'stale_bundle', request_id: 'stale' } },
  }))
  const refreshed = page.waitForResponse('**/search/catalog')
  await page.getByRole('searchbox').press('Enter')
  await refreshed
  await expect(page.locator('.hit')).toHaveCount(0)
})

test('refresh the visible catalog and discard only the affected build', async ({ page }) => {
  const select = page.getByRole('combobox', { name: 'Collection', exact: true })
  await select.selectOption('fixture')
  const first = await submit(page, 'inference')
  const fixture = (await (await page.request.get('/search/catalog')).json())
    .find((item: { bundle_alias: string }) => item.bundle_alias === 'fixture')
  const other = { ...fixture, bundle_alias: 'second', name: 'Second collection' }
  let entries = [other, fixture]
  await page.route('**/search/catalog', route => route.fulfill({ json: entries }))
  await expect(select.locator('option[value=second]')).toHaveCount(1)
  await expect(select).toHaveValue('fixture')
  await expect(page.locator('.run-query')).toHaveText('“inference”')

  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })
  await page.route('**/search', async route => {
    const response = await route.fetch()
    await held
    await route.fulfill({ response })
  }, { times: 1 })
  const submitted = page.waitForRequest('**/search')
  await page.getByRole('button', { name: 'Run again' }).click()
  await submitted
  try {
    entries = [other, { ...fixture, bundle_id: 'b'.repeat(64), name: 'Updated fixture', modes: ['lexical'], dense_backends: [] }]
    await page.evaluate(() => window.dispatchEvent(new Event('focus')))
    await expect(select.locator('option:checked')).toHaveText('Updated fixture')
    await expect(page.getByRole('combobox', { name: 'Retrieval mode' })).toBeDisabled()
  } finally {
    release()
    await page.unroute('**/search', undefined)
  }
  await expect(page.locator('.hit, .run-query, .previous')).toHaveCount(0)
  const next = page.waitForRequest('**/search')
  await page.getByRole('searchbox').fill('timing')
  await page.getByRole('searchbox').press('Enter')
  expect((await next).postDataJSON().expected_bundle_id).toBe('b'.repeat(64))
  expect(first.bundle_id).not.toBe('b'.repeat(64))
})

test('removing the selected collection clears results without a new search', async ({ page }) => {
  const select = page.getByRole('combobox', { name: 'Collection', exact: true })
  await select.selectOption('fixture')
  await submit(page, 'inference')
  await submit(page, 'training')
  const entries = await (await page.request.get('/search/catalog')).json()
  const other = { ...entries[0], bundle_alias: 'other', name: 'Remaining collection' }
  await page.route('**/search/catalog', route => route.fulfill({ json: [other] }))
  await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')))
  await expect(select).toHaveValue('other')
  await expect(page.locator('.hit, .run-query, .previous, .save-run')).toHaveCount(0)
})

test('clear the prior result and explain a stale response even before catalog changes', async ({ page }) => {
  await submit(page, 'inference')
  await expect(page.locator('.hit').first()).toBeVisible()
  await page.route('**/search', r => r.fulfill({
    status: 409, json: { error: { code: 'stale_bundle', request_id: 'changed' } },
  }))
  await page.getByRole('searchbox').press('Enter')
  await expect(page.getByRole('alert')).toContainText('Collection changed')
  await expect(page.locator('.hit')).toHaveCount(0)
})
