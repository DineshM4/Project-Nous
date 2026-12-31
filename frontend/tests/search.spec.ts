import { verifyExport } from './export'
import { expect, test, type Page } from '@playwright/test'
import type { Run } from '../src/api/search'
import walkthrough from '../../tests/fixtures/search/walkthrough.json' with { type: 'json' }

const settings = (page: Page) => page.locator('#search-form').getByText('Settings', { exact: true })

async function submit(page: Page, query: string): Promise<Run> {
  await page.getByRole('searchbox').fill(query)
  const reply = page.waitForResponse('**/search')
  await page.getByRole('searchbox').press('Enter')
  const response = await reply
  expect(response.status()).toBe(200)
  const run = await response.json()
  await expect(page.getByRole('button', { name: 'Run again' })).toBeVisible()
  await expect(page.locator('.results > .run-details > .run-query')).toHaveText('“' + query + '”')
  return run
}

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  await page.getByLabel('Collection', { exact: true }).selectOption('fixture')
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
  await expect(hits.nth(2).locator('.selected')).toBeVisible()
  const diagnostics = page.locator('.results > .run-details')
  await expect(diagnostics.locator(':scope > summary')).toHaveText('Search diagnostics')
  await expect(diagnostics).toHaveJSProperty('open', false)
  await page.getByText('Evidence for AI · 5 blocks').click()
  await expect(page.getByText('· 5 blocks · flat', { exact: true })).toBeVisible()
  await expect(page.locator('.evidence article')).toHaveCount(5)
  await expect(page.locator('.evidence article').first()).toHaveAttribute('id', 'evidence-1')
  await expect(page.locator('.evidence')).not.toContainText('Evidence mapping')
  await expect(page.locator('.evidence article').first()).toContainText(first.results[0].text)
  const source = hits.first().getByRole('link', { name: /Open PDF at page 2/ })
  await source.focus()
  await page.keyboard.press('Enter')
  const reader = page.getByRole('complementary', { name: 'PDF reader' })
  await expect(reader.locator('iframe')).toHaveAttribute('src', /\/search\/pdf\/fixture\/.+\/2#page=2/)
  expect(page.context().pages()).toHaveLength(1)
  await page.getByRole('button', { name: 'Close PDF' }).click()
  await expect(reader).toHaveCount(0)
  await expect(source).toBeFocused()

  await verifyExport(page, first)
  expect(first.config).toMatchObject(walkthrough)
  expect(first.context.used_tokens).toBe(372)
  const cap = first.context.decisions[0].attempts[0].trial_tokens!
  expect(cap).toBe(83)
  await settings(page).click()
  await page.getByLabel('Token budget').fill(String(cap))
  await expect(page.locator('.results .previous')).toHaveCount(0)
  const next = await submit(page, query)
  await expect(page.locator('.previous > summary').getByText('Previous run', { exact: true })).toBeVisible()
  await expect(page.locator('.previous > summary').getByText('372 / 1,024 tokens', { exact: true })).toBeVisible()
  await page.locator('.previous > summary').click()
  await expect(page.locator('.previous')).toContainText('same index')
  await expect(page.locator('.previous .run-details > summary')).toHaveText('Search diagnostics')
  await expect(page.locator('.previous .run-details')).toHaveJSProperty('open', false)
  await expect(diagnostics).toHaveJSProperty('open', false)
  await page.locator('.previous > summary').click()
  await expect(hits.nth(2)).toContainText('Adding this passage would use 155 tokens, over the budget of 83.')
  await expect(page.locator('.results > .run-details')).toContainText('Final #3 · Omitted')
  await expect(page.locator('.dropped')).toHaveCount(0)
  expect(next.bundle_id).toBe(first.bundle_id)
  expect(next.results).toEqual(first.results)
  expect(next.context.supplied_ids).toEqual([first.results[0].passage_id])
  for (const [i, decision] of next.context.decisions.entries()) {
    const row = hits.nth(i)
    await expect(row.locator('.excerpt')).toContainText(next.results[i].text)
    await expect(row.locator('.hit-head span')).toHaveText(decision.decision === 'supplied' ? 'Selected' : 'Omitted')
    await expect(row.locator('.reason')).toContainText(String(decision.attempts[0].trial_tokens))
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
  const alphaPath = `/search/pdf/fixture/${filtered.bundle_id}/${filtered.results[0].passage_id}/1#page=1`
  expect(await alpha.getAttribute('href')).toContain(alphaPath)
  const sourceResponse = await page.request.get(alphaPath)
  expect(sourceResponse.ok()).toBe(true)
  expect(sourceResponse.headers()['content-type']).toBe('application/pdf')
  expect(calls).toEqual(['/search', '/search', '/search'])
  await page.setViewportSize({ width: 390, height: 844 })
  await hits.first().getByText('Match details').click()
  await expect(hits.first().locator('blockquote')).toHaveText(filtered.results[0].text)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Explore' })).toBeVisible()
  await expect(page.getByRole('searchbox')).toBeVisible()
})

test('each budget bar uses its own successful run, including with Settings closed', async ({ page }) => {
  await page.getByLabel('Collection', { exact: true }).selectOption(walkthrough.bundle_alias)
  const first = await submit(page, walkthrough.query)
  await expect(page.getByRole('progressbar')).toHaveCount(1)
  await expect(page.locator('.previous')).toHaveCount(0)
  await settings(page).click()
  await page.getByLabel('Token budget').fill('160')
  await settings(page).click()
  await expect(page.getByRole('progressbar')).toHaveAttribute('max', '1024')
  const second = await submit(page, walkthrough.query)
  expect(second.bundle_id).toBe(first.bundle_id)
  expect(second.context.used_tokens).toBe(152)
  expect(second.context.supplied_ids).toHaveLength(2)
  for (const [name, run] of [['Current run', second], ['Previous run', first]] as const) {
    const bar = page.getByRole('progressbar', { name: name + ' context tokens used' })
    await expect(bar).toHaveAttribute('value', String(run.context.used_tokens))
    await expect(bar).toHaveAttribute('max', String(run.context.cap_tokens))
  }
  await expect(page.locator('.hit .selected')).toHaveCount(2)
  await expect(page.locator('.hit .omitted')).toHaveCount(3)
  const third = page.locator('.hit').nth(2)
  await third.getByText('Match details').click()
  await expect(third.locator('.reason')).toContainText('over the budget of 160')
  await expect(third.locator('.delta')).toBeVisible()
})

test('Explore opens on a direct quote without lab controls or a cloud prompt', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 })
  await page.reload()
  await expect(page.getByRole('heading', { name: 'Explore' })).toBeVisible()
  const collection = page.getByLabel('Collection', { exact: true })
  if (await collection.locator('option[value=papers]').count()) await expect(collection).toHaveValue('papers')
  await collection.selectOption('fixture')
  await expect(page.locator('#coverage')).toHaveCount(0)
  await page.getByLabel('Paper', { exact: true }).selectOption('synthetic-alpha-v1')
  const response = page.waitForResponse('**/search')
  await page.getByRole('button', { name: /How long are/ }).click()
  const run = await (await response).json()
  expect(run.config).toMatchObject({ bundle_alias: 'fixture', document_ids: ['synthetic-alpha-v1'],
    k: 5, context_tokens: 1024, expansion: 'parent', generate: false, rewrite: false })
  await expect(page.locator('.reading > article')).toContainText('one hundred words')
  await expect(page.locator('.reading > article a')).toHaveAttribute('href', /\/1#page=1/)
  await expect(page.locator('input[type=checkbox], .advanced, .preset, .source-info, .run-meta, .evidence')).toHaveCount(0)
  await expect(page.getByText('Send to Google and answer')).toHaveCount(0)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.getByText('Inspect in Lab →').click()
  await expect(page.locator('.run-details .run-query')).toContainText(run.config.query)
})

test('distinguish no hits, empty context, and a failed rerun', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 })
  await submit(page, 'zzzeroxtest')
  await expect(page.getByText(/No matching passages/)).toBeVisible()
  await settings(page).click()
  await page.getByLabel('Token budget').fill('13')
  await submit(page, 'inference')
  await expect(page.getByText(/No passages selected/)).toBeVisible()
  await page.route('**/search', route => route.fulfill({
    status: 503, json: { error: { code: 'service_unavailable', request_id: 'retry-id' } },
  }))
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toBeInViewport()
  await expect(page.getByRole('alert')).toContainText('Search is unavailable')
  await expect(page.getByRole('alert')).not.toContainText('retry-id')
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
    if (fault === 'omitted trial size') {
      await settings(page).click()
      await page.getByLabel('Token budget').fill('13')
    }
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


test('local reranking exports the full pool and rejects inconsistent rank changes', async ({ page }) => {
  test.skip(process.env.NOUS_RERANK_TEST !== '1', 'requires the pinned MiniLM cross-encoder')
  await page.getByRole('combobox', { name: 'Collection', exact: true }).selectOption('fixture')
  await settings(page).click()
  await page.getByLabel('Top k').fill('3')
  await page.getByRole('combobox', { name: 'Reranking' }).selectOption('on')
  const run = await submit(page, walkthrough.query)
  expect(run.reranker!.movements.length).toBeGreaterThan(3)
  expect(run.reranker!.movements.some(m => m.before_rank > 3 && m.after_rank <= 3)).toBeTruthy()
  await expect(page.locator('.hit').first()).toContainText('Before reranking #')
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

test('select live Qdrant exact by default and switch to approximate', async ({ page }) => {
  test.skip(process.env.NOUS_QDRANT_TEST !== '1', 'requires the verified local service')
  test.setTimeout(90000)
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('scifact')
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('dense')
  await settings(page).click()
  const engine = page.getByRole('combobox', { name: 'Semantic search backend' })
  await expect(engine).toHaveValue('qdrant-exact')
  for (const backend of ['qdrant-exact', 'qdrant']) {
    await engine.selectOption(backend)
    const run = await submit(page, 'How does sleep affect recovery from infection?')
    await verifyExport(page, run)
    expect(run.config.dense_backend).toBe(backend)
    expect(run.qdrant).toMatchObject(backend === 'qdrant' ?
      { exact: false, ef: 64 } : { exact: true, ef: null })
    await expect(page.getByRole('alert')).toHaveCount(0)
  }
})

test('run the offline MiniLM modes against the local fixture when installed', async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  const dense = catalog.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture')
  test.skip(!dense?.modes.includes('hybrid'), 'Requires the optional MiniLM fixture and model profile')
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('fixture')
  const mode = page.getByRole('combobox', { name: 'Retrieval mode' })
  await expect(mode.locator('option')).toHaveText(['Keyword search (BM25)', 'Semantic search (Cosine)', 'Hybrid search (RRF)'])
  await mode.selectOption({ label: 'Semantic search (Cosine)' })
  await settings(page).click()
  await expect(page.getByLabel('Depth')).toHaveCount(0)
  const query = 'Which method finds passages before writing an answer?'
  const exact = await submit(page, query)
  expect(exact.encoder?.model).toBe('sentence-transformers/all-MiniLM-L6-v2')
  await mode.selectOption('hybrid')
  const hybrid = await submit(page, query)
  await verifyExport(page, hybrid)
  expect(hybrid.branches.dense?.slice(0, 5).map(h => h.passage_id)).toEqual(exact.results.map(h => h.passage_id))
  await expect(page.locator('.components').first()).toContainText(/Keyword .* · Semantic /)

  const wide = await submit(page, walkthrough.query)
  const alpha = wide.results[2]
  expect(alpha.text).toBe('Alpha retrieves passages of one hundred words.')
  await page.getByLabel('Top k').fill('2')
  const narrow = await submit(page, walkthrough.query)
  expect(narrow.branches).toEqual(wide.branches)
  expect(narrow.branches.lexical![2].passage_id).toBe(alpha.passage_id)
  expect(narrow.branches.dense![4].passage_id).toBe(alpha.passage_id)
  expect(narrow.context.decisions.map(d => d.passage_id)).not.toContain(alpha.passage_id)
  const details = page.locator('.results > .run-details')
  await details.locator(':scope > summary').click()
  await expect(details).toContainText('RRF adds 1 / (60 + rank)')
  const candidates = new Set([...narrow.branches.lexical!, ...narrow.branches.dense!].map(h => h.passage_id))
  await expect(details).toContainText(candidates.size + ' distinct passages')
  await details.getByText('Keyword candidates · ' + narrow.branches.lexical!.length).click()
  await expect(details.locator('details[open] small').nth(2)).toContainText('Below top 2 after fusion')
  await expect(page.locator('.hit')).toHaveCount(2)
  await expect(page.locator('.hits')).not.toContainText('over budget')
  await expect(page.locator('.dropped')).toContainText('Previously #3 · Selected → Below top 2 after fusion')
  await expect(page.locator('.dropped')).toContainText(alpha.text)

  await page.getByLabel('Depth').fill('12')
  await page.getByLabel('RRF constant').fill('40')
  const custom = await submit(page, walkthrough.query)
  expect(custom.config).toMatchObject({ mode: 'hybrid', component_depth: 12, rrf_constant: 40, dense_backend: 'qdrant-exact' })
  await expect(page.locator('.components').filter({ hasText: 'Semantic #1' })).toHaveCount(1)
  expect(custom.branches.dense![0].contribution).toBeCloseTo(1 / 41, 6)
  await page.route('**/search', async route => {
    const run = await (await route.fetch()).json()
    run.branches.dense[0].contribution = null
    await route.fulfill({ json: run })
  })
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toContainText('did not match')
})

test('each workspace has its own guide, including on a narrow screen', async ({ page }) => {
  const header = page.getByRole('banner')
  for (const [view, step] of [['Library', 'Add papers'], ['Explore', 'Check the source'], ['Lab', 'Compare two runs']]) {
    await header.getByRole('button', { name: view, exact: true }).click()
    const name = view + ' guide'
    const trigger = header.getByRole('button', { name, exact: true })
    await expect(header.getByRole('button', { name: /guide$/ })).toHaveCount(1)
    await expect(header.getByRole('button', { name: 'Lab glossary' })).toHaveCount(view === 'Lab' ? 1 : 0)
    await expect(header).not.toContainText(/Local search|Gemini on/)
    for (const width of [1280, 320]) {
      await page.setViewportSize({ width, height: width === 320 ? 510 : 800 })
      if (view === 'Lab') {
        const glossary = header.getByRole('button', { name: 'Lab glossary' })
        await expect(glossary).toBeInViewport()
        expect((await glossary.boundingBox())!.y).toBe((await trigger.boundingBox())!.y)
      }
      await trigger.click()
      const guide = page.getByRole('dialog', { name, exact: true })
      await expect(guide.getByRole('heading', { name: step })).toBeVisible()
      await expect(guide.getByRole('listitem')).toHaveCount(4)
      expect(await guide.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
      if (width === 320) {
        await guide.evaluate(el => { el.scrollTop = el.scrollHeight })
        const close = guide.getByRole('button', { name: 'Close guide' })
        await expect(close).toBeInViewport()
        await close.click()
      } else await page.mouse.click(5, 5)
      await expect(guide).toBeHidden()
      await expect(trigger).toBeFocused()
    }
  }
})

test('keyboard guide, collection coverage and example search fit a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 })
  await page.getByRole('button', { name: 'Lab guide' }).focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog')).toBeVisible()
  for (const label of ['Lab glossary', 'Search diagnostics', 'Evidence for AI', 'Match details', 'full JSON export']) {
    await expect(page.getByRole('dialog')).toContainText(label)
  }
  await page.getByRole('dialog').getByText('Try a budget comparison', { exact: false }).click()
  await expect(page.getByRole('dialog').getByText(/100 passages/)).toBeVisible()
  await page.keyboard.press('Escape')
  await page.keyboard.press('Tab')
  const glossary = page.getByRole('button', { name: 'Lab glossary' })
  await expect(glossary).toBeFocused()
  await page.keyboard.press('Enter')
  const panel = page.getByRole('dialog', { name: 'Lab glossary' })
  await expect(panel).toBeVisible()
  await expect(panel.locator('dt:visible')).toHaveText([
    'Keyword search (BM25)', 'Semantic search (Cosine)', 'Hybrid search (RRF)',
    'Search diagnostics', 'Evidence for AI', 'Match details',
  ])
  const options = panel.locator('details').filter({ hasText: 'Search settings' })
  await options.locator('summary').click()
  await expect(options.locator('dt:visible')).toHaveText([
    'Query rewriting', 'Top k', 'Token budget', 'Evidence expansion',
    'Semantic search backend', 'Depth', 'RRF constant',
    'Reranking', 'Relevance vs. diversity (MMR)', 'MMR pool', 'MMR relevance',
  ])
  await expect(options.locator('dd:visible')).toHaveCount(11)
  await expect(options).toContainText('only your question to Gemini')
  await expect(options).toContainText('Qdrant approximate')
  await expect(options).toContainText('near 1 to favor close matches, near 0 to favor passages that add new information')
  await expect(options).toContainText('20 keyword matches and 20 semantic matches')
  const advanced = panel.locator('details').filter({ hasText: 'Advanced terms' })
  await advanced.locator('summary').click()
  await expect(advanced.locator('dt:visible')).toHaveText([
    'Reciprocal rank fusion (RRF)', 'Cross-encoder reranking', 'Maximal marginal relevance (MMR)',
  ])
  await expect(advanced.locator('dd:visible')).toHaveCount(3)
  expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true)
  await page.keyboard.press('Escape')
  await expect(glossary).toBeFocused()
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
  await expect(page.locator('.results > .run-details > .run-query')).toHaveText('“' + walkthrough.query + '”')
  await expect(page.locator('.results')).toBeFocused()
  await expect(page.locator('.hit').first()).toBeInViewport()
  await page.keyboard.press('Tab')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('button', { name: 'Save run JSON' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('Lab shows MMR pool and relevance only in hybrid mode and explains how to enable them', async ({ page }) => {
  const [fixture] = await (await page.request.get('/search/catalog')).json()
  await page.route('**/search/catalog', route => route.fulfill({ json: [{ ...fixture,
    modes: ['lexical', 'dense', 'hybrid'], dense_backends: ['qdrant-exact'],
  }] }))
  await page.reload()
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  await settings(page).click()
  const mode = page.getByLabel('Retrieval mode')
  const rerank = page.getByLabel('Reranking')
  const weight = page.getByRole('spinbutton', { name: 'Relevance vs. diversity (MMR)', exact: true })
  const hint = 'Higher values favor relevance. Lower values favor variety. Leave blank to disable.'
  const pool = page.getByLabel('MMR pool')
  const relevance = page.getByLabel('MMR relevance')
  const k = page.getByLabel('Top k')
  for (const method of ['lexical', 'dense']) {
    await mode.selectOption(method)
    await expect(weight).toBeVisible()
    await expect(weight).toHaveAccessibleDescription(hint)
    await expect(page.getByText(hint, { exact: true })).toBeVisible()
    const columnWidth = await page.getByLabel('Evidence expansion').evaluate(el => el.offsetWidth)
    await expect(rerank).toHaveJSProperty('offsetWidth', columnWidth)
    await expect(weight).toHaveJSProperty('offsetWidth', columnWidth)
    const row = await page.locator('.method input:not([type=checkbox]), .method select')
      .evaluateAll(fields => fields.map(field => Math.round(field.getBoundingClientRect().top)))
    expect(new Set(row).size).toBe(1)
    await expect(pool).toHaveCount(0)
    await expect(relevance).toHaveCount(0)
  }
  await mode.selectOption('hybrid')
  await expect(weight).toHaveAccessibleDescription(hint)
  await expect(pool).toBeVisible()
  await expect(relevance).toBeVisible()
  await expect(pool).toBeDisabled()
  await expect(relevance).toBeDisabled()
  await expect(pool).toHaveAccessibleDescription(/Reranking.*Relevance vs\. diversity/)
  await expect(relevance).toHaveAccessibleDescription(/Enable MMR pool.*above Top k/)
  await rerank.selectOption('on')
  await expect(pool).toHaveAccessibleDescription(/Relevance vs\. diversity.*from 0 to 1/)
  await weight.fill('1.2')
  await expect(pool).toBeDisabled()
  await weight.fill('0')
  await expect(pool).toBeEnabled()
  await expect(relevance).toBeDisabled()
  await expect(relevance).toHaveAccessibleDescription(/from 6 to 20 in MMR pool/)
  for (const invalid of ['5', '5.5', '21']) {
    await pool.fill(invalid)
    await expect(relevance).toBeDisabled()
  }
  await pool.fill('10')
  await expect(relevance).toBeEnabled()
  await relevance.selectOption('cross_encoder')
  await k.fill('10')
  await expect(relevance).toBeDisabled()
  await expect(relevance).toHaveAccessibleDescription(/from 11 to 20 in MMR pool/)
  await k.fill('20')
  await expect(pool).toBeDisabled()
  await expect(pool).toHaveAccessibleDescription(/Top k between 1 and 19/)
  await k.fill('5')
  await expect(relevance).toBeEnabled()
  await pool.fill('')
  await expect(relevance).toBeDisabled()
  await pool.fill('20')
  await expect(relevance).toBeEnabled()
  for (const disable of [() => weight.fill(''), () => rerank.selectOption('off')]) {
    await disable()
    await expect(pool).toBeDisabled()
    await expect(relevance).toBeDisabled()
    await expect(pool).toBeVisible()
    await expect(relevance).toBeVisible()
    await rerank.selectOption('on')
    await weight.fill('0.5')
    await expect(relevance).toBeEnabled()
  }
})

test('Lab glossary covers every setting including conditional hybrid controls', async ({ page }) => {
  const [fixture] = await (await page.request.get('/search/catalog')).json()
  await page.route('**/search/catalog', route => route.fulfill({ json: [{ ...fixture,
    modes: ['lexical', 'dense', 'hybrid'], dense_backends: ['qdrant-exact', 'qdrant'], rewrite_available: true,
  }] }))
  await page.reload()
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  await page.getByLabel('Retrieval mode').selectOption('hybrid')
  await settings(page).click()
  await page.getByLabel('Reranking').selectOption('on')
  await page.getByLabel('Relevance vs. diversity (MMR)').fill('0.5')
  await page.getByLabel('MMR pool').fill('10')
  await expect(page.getByLabel('MMR relevance')).toBeVisible()
  const controls = page.locator('.advanced')
  await page.getByRole('button', { name: 'Lab glossary' }).click()
  const panel = page.getByRole('dialog', { name: 'Lab glossary' })
  await panel.getByText('Search settings', { exact: true }).click()
  const terms = await panel.locator('details dt:visible').allTextContents()
  await expect(controls.locator('input, select')).toHaveCount(terms.length)
  for (const term of terms) await expect(controls.getByLabel(term)).toHaveCount(1)
  await page.keyboard.press('Escape')
  await expect(page.getByLabel('MMR pool')).toHaveValue('10')
})

test('Lab keeps the collection and method readable with a long paper title', async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  const papers = catalog.find((b: { bundle_alias: string }) => b.bundle_alias === 'papers')
  test.skip(!papers, 'Requires the AI research papers collection')
  // Exercise a split index and the mode selector even on lexical-only test machines.
  await page.route('**/search/catalog', route => route.fulfill({ json: [{ ...papers, passage_count: 1500,
    modes: ['lexical', 'dense', 'hybrid'], dense_backends: ['qdrant-exact'] }] }))
  await page.reload()
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  const paper = page.getByLabel('Paper', { exact: true })
  const coverage = page.locator('#coverage')
  const widths = () => page.locator('.filters select:not([name=paper])').evaluateAll(els => els.map(el => el.clientWidth))
  for (const width of [761, 1280, 1838]) {
    await page.setViewportSize({ width, height: 900 })
    await paper.selectOption('')
    await expect(coverage).toHaveText('Searching the full text of 8 papers (1,500 searchable passages).')
    await page.getByLabel('Retrieval mode').selectOption('dense')
    // The default scope should be readable even with the longest method name.
    expect(await paper.evaluate(el => {
      const style = getComputedStyle(el)
      const context = document.createElement('canvas').getContext('2d')!
      context.font = style.font
      return context.measureText('All papers').width + parseFloat(style.paddingRight) <= el.clientWidth + 1
    })).toBe(true)
    const original = await widths()
    await paper.selectOption('2403.14403v2')
    await expect(paper).toHaveAttribute('title', /^Adaptive-RAG:/)
    await expect(coverage).toContainText('this paper only')
    await expect(coverage).not.toContainText('1,500')
    expect(await widths()).toEqual(original)
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  }
})

test('search a full-paper appendix and SciFact records separately', async ({ page }) => {
  const collection = page.getByRole('combobox', { name: 'Collection', exact: true })
  const entries = await (await page.request.get('/search/catalog')).json()
  const aliases = entries.map((b: { bundle_alias: string }) => b.bundle_alias)
  expect(new Set(aliases).size).toBe(aliases.length)
  test.skip(!aliases.includes('papers') || !aliases.includes('scifact'), 'Requires both research collections')
  await page.setViewportSize({ width: 375, height: 812 })
  await page.reload()
  await expect(collection).toHaveValue('papers')
  await expect(page.getByLabel('Paper', { exact: true })).toHaveValue('')
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  await expect(collection).toHaveValue('papers')
  const papers = entries.find((b: { bundle_alias: string }) => b.bundle_alias === 'papers')
  expect(papers.dataset_id).toBe('nous-full-papers')
  expect(papers).not.toHaveProperty('approved_count')
  expect(entries.some((b: { dataset_id: string }) => b.dataset_id === 'nous-approved-papers')).toBe(false)
  await expect(page.locator('#coverage')).toContainText('full text of 8 papers')
  const paper = page.getByRole('combobox', { name: 'Paper', exact: true })
  await paper.selectOption('2112.04426v3')
  const filtered = await submit(page, 'Sharing embeddings')
  await expect(page.locator('.results-title')).toBeInViewport()
  await verifyExport(page, filtered)
  expect(filtered.results.every(h => h.document_id === '2112.04426v3')).toBe(true)
  const first = page.locator('.hit').first()
  await expect(first.getByRole('link')).toHaveAttribute('href', /\/search\/pdf\/papers\/.+\/30#page=30/)
  await expect(first.locator('.source-info a')).toHaveAttribute('href', /original=true#page=30$/)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await collection.selectOption('scifact')
  await expect(paper).toHaveCount(0)
  await expect(first).toHaveCount(0)
  await expect(page.getByText('5,183 titles and abstracts only')).toBeVisible()
  const records = await submit(page, 'What influences memory consolidation during sleep?')
  expect(records.config.document_ids).toBeNull()
  await first.getByText('Match details').click()
  await expect(first.locator('blockquote')).toHaveText(records.results[0].text)
  await verifyExport(page, records)
  await expect(first.getByRole('link')).toHaveCount(0)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('MMR reorders packing without changing matches', async ({ page }) => {
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('fixture')
  await settings(page).click()
  test.skip(!await page.getByLabel('Relevance vs. diversity (MMR)').count(), 'requires fixture vectors')
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('hybrid')
  await page.getByLabel('Token budget').fill('230')
  const baseline = await submit(page, walkthrough.query)
  await page.getByLabel('Relevance vs. diversity (MMR)').fill('0.7')
  const diverse = await submit(page, walkthrough.query)
  expect(diverse.results).toEqual(baseline.results)
  expect(diverse.mmr).toHaveLength(5)
  expect(diverse.context.supplied_ids).toEqual(diverse.mmr!.slice(0, 3))
  await verifyExport(page, diverse)
})

test('Explore keeps long titles clear of Search and widens a single-paper search only on request', async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  const papers = catalog.find((b: { bundle_alias: string }) => b.bundle_alias === 'papers')
  test.skip(!papers, 'Requires the AI research papers collection')
  await page.route('**/search/catalog', route => route.fulfill({ json: [{ ...papers, rewrite_available: true }] }))
  const scopes: (string[] | null)[] = []
  await page.route('**/search', async route => {
    const body = route.request().postDataJSON()
    scopes.push(body.document_ids)
    const data = await (await route.fetch({ postData: { ...body, generate: false } })).json()
    data.config.generate = true
    data.answer = { status: 'insufficient', claims: [], model: 'mock',
      prompt_version: 'test', estimated_input_tokens: 400, input_tokens: null, output_tokens: null }
    await route.fulfill({ json: data })
  })
  await page.addInitScript(() => Object.defineProperty(navigator, 'userAgent', { value: 'Firefox/145.0' }))
  await page.goto('/')
  const paper = page.getByLabel('Paper', { exact: true })
  await paper.selectOption('2310.11511v1')
  await expect(page.locator('#coverage')).toContainText('this paper only')
  await expect(page.locator('.examples')).not.toContainText('RETRO')
  await expect(page.locator('.examples')).toContainText('Self-RAG')
  const button = page.getByRole('button', { name: 'Search', exact: true })
  for (const width of [390, 900, 1470, 1838]) {
    await page.setViewportSize({ width, height: 900 })
    expect(await button.evaluate(el => {
      const label = document.createRange()
      label.selectNodeContents(el.firstChild!)
      return label.getClientRects().length === 1 && el.scrollWidth <= el.clientWidth &&
        document.documentElement.scrollWidth <= innerWidth
    })).toBe(true)
  }
  await page.getByRole('searchbox').fill('Why does RETRO precompute its nearest neighbors?')
  const response = page.waitForResponse('**/search')
  await button.click()
  const first = (await (await response).json()).results[0]
  const notice = page.locator('.reading .notice')
  await expect(notice).toContainText('Only one paper was searched. Try again with All papers.')
  await expect(notice.getByRole('button', { name: 'Search all papers' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Top search match' })).toBeVisible()
  await expect(page.locator('.reading > article blockquote')).toHaveText(first.text)
  await expect(page.locator('.reading > article a')).toHaveAttribute('href', new RegExp('/' + first.locator.value + '#page=' + first.locator.value + '$'))
  await page.locator('.reading > article a').click()
  await expect(page.locator('iframe')).toHaveAttribute('src', new RegExp('#page=' + first.locator.value + '&pagemode=none&zoom=page-fit$'))
  await page.getByRole('button', { name: 'Close PDF' }).click()
  expect(scopes).toEqual([['2310.11511v1']])
  await page.getByRole('button', { name: 'Search all papers' }).click()
  await expect(paper).toHaveValue('')
  await expect(page.locator('#coverage')).toHaveText('Gemini receives your question and selected passages. The PDF stays local.')
  await expect(page.locator('.reading')).toContainText('too slow to keep up')
  await expect(notice).toHaveText('Gemini couldn’t find enough evidence to answer.')
  await expect(page.getByRole('button', { name: 'Search all papers' })).toHaveCount(0)
  expect(scopes).toEqual([['2310.11511v1'], null])

  await paper.selectOption('2310.11511v1')
  await button.click()
  await expect(notice).toContainText('Only one paper was searched')
  await page.getByRole('button', { name: 'Inspect in Lab →' }).click()
  await expect(page.locator('.answer')).toContainText('Only one paper was searched. Choose All papers')
})

test('Explore links to the precise quote in a real paper and labels abstract-only results', async ({ page }) => {
  const available = await page.locator('option[value=papers], option[value=scifact]').count()
  test.skip(available !== 2, 'Requires both research collections')
  await page.getByRole('button', { name: 'Explore', exact: true }).click()
  const collection = page.getByLabel('Collection', { exact: true })
  await collection.selectOption('papers')
  await expect(page.locator('#coverage')).toHaveCount(0)
  await expect(collection).not.toHaveAttribute('aria-describedby')
  await page.getByText('Why does RETRO precompute its nearest neighbors?').click()
  const quote = page.locator('.reading > article')
  await expect(quote).toContainText('too slow to keep up')
  await expect(quote.getByRole('link')).toHaveAttribute('href', /\/4\?start=\d+&end=\d+#page=4/)
  await quote.getByRole('link').click()
  await page.getByRole('button', { name: 'Explore guide' }).click()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toBeHidden()
  await expect(page.locator('iframe')).toHaveAttribute('src', /#page=4/)
  expect(await page.locator('.workspace-content').evaluate(el => el.clientWidth)).toBeCloseTo(page.viewportSize()!.width / 2, -1)
  await page.setViewportSize({ width: 390, height: 820 })
  await expect(page.locator('iframe')).toHaveAttribute('src', /zoom=46,/)
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await collection.selectOption('scifact')
  await expect(page.locator('iframe')).toHaveCount(0)
  await expect(page.locator('#coverage')).toHaveCount(0)
  await page.getByRole('button', { name: /How does sleep/ }).click()
  await expect(quote).toContainText('Abstract')
  await expect(page.locator('.reading a')).toHaveCount(0)
})

test('a full-paper neighbor fits at the exact cap and disappears one token below', async ({ page }) => {
  const entries = await (await page.request.get('/search/catalog')).json()
  test.skip(!entries.some((b: { bundle_alias: string; dense_backends: string[] }) =>
    b.bundle_alias === 'papers' && b.dense_backends.length), 'requires the split full-paper index')
  await page.getByRole('combobox', { name: 'Collection' }).selectOption('papers')
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption('2403.14403v2')
  await settings(page).click()
  await page.getByLabel('Top k').fill('1')
  await page.getByRole('combobox', { name: 'Evidence expansion' }).selectOption('neighbors')
  await page.getByLabel('Token budget').fill('303')
  const wide = await submit(page, 'architecture parameters adaption')
  const [block] = wide.context.evidence
  expect(block.text).toContain('tailored strategies')
  expect(block.text.endsWith(wide.results[0].text)).toBeTruthy()
  expect(block.context_only).toHaveLength(1)
  await page.locator('.evidence > summary').click()
  await expect(page.locator('.evidence article > blockquote')).toHaveText(block.text)
  await expect(page.locator('.evidence article > div blockquote')).toHaveText(wide.results[0].text)
  await page.getByLabel('Token budget').fill('302')
  const tight = await submit(page, wide.config.query)
  expect(tight.results).toEqual(wide.results)
  expect(tight.context.evidence[0].text).toBe(tight.results[0].text)
  expect(tight.context.decisions[0].attempts).toContainEqual(expect.objectContaining({
    proposal: 'previous', reason: 'over_budget', trial_tokens: 303,
  }))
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
  const refreshed = page.waitForResponse('**/search/catalog')
  await page.getByRole('searchbox').press('Enter')
  await refreshed
  await expect(page.getByRole('alert')).toContainText('Collection changed')
  await expect(page.locator('.hit')).toHaveCount(0)
})

test('Lab-only rewrite consent and signed answer reuse', async ({ page }) => {
  const [fixture] = await (await page.request.get('/search/catalog')).json()
  const privateId = 'u_' + 'a'.repeat(32)
  await page.route('**/search/catalog', route => route.fulfill({ json: [
    { ...fixture, rewrite_available: true },
    { ...fixture, rewrite_available: true, bundle_alias: privateId, dataset_id: privateId, name: 'Private' },
  ] }))
  const requests: (Run['config'] & { reuse?: Run['rewrite'] })[] = []
  const query = 'When is retrieval used?'
  const effective = 'retrieval timing'
  await page.route('**/search', async route => {
    const body = route.request().postDataJSON()
    requests.push(body)
    if (!body.rewrite) return route.continue()
    const local = { ...body, query: effective, generate: false, rewrite: false, reuse: undefined }
    const run = await (await route.fetch({ postData: local })).json()
    run.config = { ...run.config, query, rewrite: true, generate: body.generate }
    run.rewrite = { requested: true, applied: true, effective_query: effective, status: 'applied', latency_ms: 17,
      reason: null, model: 'mock', prompt_version: 'v1', signature: 'b'.repeat(64) }
    if (body.generate) run.answer = { status: 'insufficient', claims: [], model: 'mock', prompt_version: 'v1',
      estimated_input_tokens: null, input_tokens: null, output_tokens: null }
    await route.fulfill({ json: run })
  })
  await page.reload()
  const toggle = page.getByLabel('Query rewriting')
  await expect(toggle).toHaveCount(0)
  await page.getByRole('button', { name: 'Lab', exact: true }).click()
  await settings(page).click()
  await expect(toggle).not.toBeChecked()
  await toggle.check()
  await expect(page.locator('.sharing')).toContainText('Gemini will rewrite')
  const collection = page.getByLabel('Collection', { exact: true })
  await collection.selectOption(privateId)
  await expect(page.locator('.rewrite input')).not.toBeChecked()
  await collection.selectOption(fixture.bundle_alias)
  await expect(page.locator('.rewrite input')).not.toBeChecked()
  await settings(page).click()
  await toggle.check()
  const field = page.getByRole('searchbox')
  await field.fill(query)
  expect(requests).toHaveLength(0)
  const reply = page.waitForResponse('**/search')
  await field.press('Enter')
  const first = await (await reply).json()
  await page.locator('.run-details > summary').click()
  await expect(page.getByText(/Retrieval query ·/)).toContainText(effective)
  await expect(field).toHaveValue(query)
  const answer = page.waitForResponse('**/search')
  await page.getByText('Send to Google and answer').click()
  const answered = await (await answer).json()
  await expect(page.locator('.answer')).toContainText('Insufficient evidence')
  await expect(page.locator('.answer')).not.toContainText('Only one paper')
  expect(requests[1]).toEqual({ ...requests[0], generate: true, reuse: first.rewrite })
  await expect(field).toHaveValue(query)
  await toggle.uncheck()
  await expect(page.locator('.results > .run-details')).toContainText(effective)
  await verifyExport(page, answered)
  expect(requests).toHaveLength(2)
  await submit(page, query)
  expect(requests[2]).toEqual({ ...requests[0], rewrite: false })
  await expect(page.locator('.previous .run-details')).toContainText(effective)
  await expect(page.locator('.results > .run-details')).toContainText('Query rewriting · Off')
  await toggle.check()
  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })
  await page.route('**/search', async route => {
    await held
    await route.fulfill({ json: first })
  }, { times: 1 })
  const pending = page.waitForRequest('**/search')
  await field.press('Enter')
  expect((await pending).postDataJSON().rewrite).toBe(true)
  await toggle.uncheck()
  release()
  await page.unrouteAll({ behavior: 'wait' })
  await expect(page.locator('.sharing')).toHaveCount(0)
  await expect(page.locator('.results > .run-details')).toContainText('Query rewriting · Off')
})

test('Only Explore requests answers by default when Gemini is configured', async ({ page }) => {
  const catalog = await (await page.request.get('/search/catalog')).json()
  await page.route('**/search/catalog', route => route.fulfill({
    json: [{ ...catalog[0], rewrite_available: true }],
  }))
  await page.reload()
  for (const view of ['Lab', 'Explore']) {
    await page.getByRole('button', { name: view, exact: true }).click()
    const field = page.getByRole('searchbox')
    await field.fill('retrieval')
    const reply = page.waitForResponse('**/search')
    await field.press('Enter')
    const response = await reply
    expect(response.request().postDataJSON()).toMatchObject({ rewrite: false, generate: view === 'Explore' })
    expect((await response.json()).rewrite).toMatchObject({ requested: false, status: 'disabled' })
  }
})

test('Inspect in Lab retains the completed run when Qdrant goes offline', async ({ page }) => {
  test.skip(process.env.NOUS_QDRANT_TEST !== '1', 'requires the verified local service')
  await page.getByRole('button', { name: 'Explore', exact: true }).press('Enter')
  await page.getByLabel('Collection', { exact: true }).selectOption('fixture')
  const field = page.getByRole('searchbox')
  await field.fill(walkthrough.query)
  const reply = page.waitForResponse('**/search')
  await field.press('Enter')
  const run = await (await reply).json()
  expect(run.config.dense_backend).toBe('qdrant-exact')
  let transferred = false
  await page.route('**/search/catalog', async route => {
    const data = await (await route.fetch()).json()
    if (transferred) Object.assign(data.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture'),
      { modes: ['lexical'], dense_backends: [], vector_error: 'qdrant_unavailable' })
    await route.fulfill({ json: data })
  })
  const inspect = page.getByRole('button', { name: 'Inspect in Lab →' })
  await inspect.focus()
  transferred = true
  await inspect.press('Enter')
  await expect(page.locator('.run-details .run-query')).toContainText(run.config.query)
  await expect(page.getByText(/Local Qdrant is unavailable/)).toBeVisible()
  await expect(page.getByLabel('Retrieval mode')).toHaveValue('lexical')
  const next = await submit(page, walkthrough.query)
  expect(next.config.mode).toBe('lexical')
  expect(next.config.dense_backend).toBeNull()
})

test('same-build service changes preserve the Lab draft, filter and last run', async ({ page }) => {
  test.skip(process.env.NOUS_QDRANT_TEST !== '1', 'requires a verified fixture')
  const mode = page.getByLabel('Retrieval mode')
  await page.getByLabel('Collection', { exact: true }).selectOption('fixture')
  const paper = page.getByRole('combobox', { name: 'Paper', exact: true })
  await paper.selectOption({ index: 1 })
  const filter = await paper.inputValue()
  const saved = await submit(page, walkthrough.query)
  await mode.selectOption('hybrid')
  await settings(page).click()
  const engine = page.getByLabel('Semantic search backend')
  await engine.selectOption('qdrant')
  await page.getByLabel('Relevance vs. diversity (MMR)').fill('0.7')
  const input = page.getByRole('searchbox')
  await input.fill('a draft query')
  let offline = true
  await page.route('**/search/catalog', async route => {
    const data = await (await route.fetch()).json()
    if (offline) Object.assign(data.find((b: { bundle_alias: string }) => b.bundle_alias === 'fixture'),
      { modes: ['lexical'], dense_backends: [], vector_error: 'qdrant_unavailable' })
    await route.fulfill({ json: data })
  })
  const hint = page.getByText(/Local Qdrant is unavailable/)
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(hint).toBeVisible()
  await expect(input).toHaveValue('a draft query')
  await expect(paper).toHaveValue(filter)
  await expect(page.locator('.run-details .run-query')).toContainText(saved.config.query)
  await input.press('Enter')
  await expect(page.getByRole('alert')).toContainText('unavailable')
  offline = false
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await expect(hint).toHaveCount(0)
  await expect(mode).toHaveValue('hybrid')
  await expect(engine).toHaveValue('qdrant')
  await expect(page.getByLabel('Relevance vs. diversity (MMR)')).toHaveValue('0.7')
  await expect(input).toHaveValue('a draft query')
  const next = await submit(page, walkthrough.query)
  expect(next.config).toMatchObject({ mode: 'hybrid', dense_backend: 'qdrant', document_ids: [filter], mmr_lambda: 0.7 })
})

test('distinguish unreadable JSON, HTTP failure and network failure without showing raw details', async ({ page }) => {
  const query = page.getByRole('searchbox')
  const alert = page.getByRole('alert')
  for (const [status, message] of [[200, 'invalid JSON'], [503, 'HTTP 503'], [0, 'Check the local service']] as const) {
    await page.route('**/search', route => status
      ? route.fulfill({ status, body: 'SECRET', contentType: 'application/json' })
      : route.abort(), { times: 1 })
    await query.fill('inference ' + status)
    await query.press('Enter')
    await expect(alert).toContainText(message)
    await expect(alert).not.toContainText('SECRET')
  }
  await submit(page, walkthrough.query)
})

test('MMR selects five of ten reranked passages before packing', async ({ page }) => {
  test.skip(process.env.NOUS_RERANK_TEST !== '1' || process.env.NOUS_QDRANT_TEST !== '1', 'requires local models and vectors')
  await page.getByRole('combobox', { name: 'Collection', exact: true }).selectOption('fixture')
  await settings(page).click()
  await page.getByRole('combobox', { name: 'Retrieval mode' }).selectOption('hybrid')
  await page.getByLabel('Reranking').selectOption('on')
  await page.getByLabel('Relevance vs. diversity (MMR)').fill('0.5')
  const original = await submit(page, walkthrough.query)
  const pool = page.getByLabel('MMR pool')
  await pool.fill('5')
  await page.getByRole('searchbox').press('Enter')
  await expect(page.getByRole('alert')).toContainText('larger than Top k')
  await pool.fill('10')
  const run = await submit(page, walkthrough.query)
  expect(run.config.mmr_pool).toBe(10)
  expect(run.reranker).toEqual(original.reranker)
  const eligible = run.reranker!.movements.slice(0, 10).map(m => m.passage_id)
  expect(eligible).toHaveLength(10)
  expect(run.mmr).toHaveLength(5)
  expect(run.results.map(h => h.passage_id)).toEqual(run.mmr)
  expect(run.mmr!.every(id => eligible.includes(id))).toBe(true)
  expect(run.context.decisions.map(d => d.passage_id)).toEqual(run.mmr)
  await expect(page.locator('.results > .run-details')).toContainText('Chose 5 of the first 10')
  await verifyExport(page, run)
  expect(run.config.mmr_relevance).toBe('cosine')
  await page.getByLabel('MMR relevance').selectOption('cross_encoder')
  const cross = await submit(page, walkthrough.query)
  expect(cross.config.mmr_relevance).toBe('cross_encoder')
  expect(cross.reranker).toEqual(run.reranker)
  expect(cross.mmr![0]).toBe(eligible[0])
  await expect(page.locator('.results > .run-details')).toContainText('cross-encoder scores scaled')
  await verifyExport(page, cross)
  const mode = page.getByLabel('Retrieval mode')
  for (const method of ['lexical', 'dense']) {
    await mode.selectOption(method)
    await expect(pool).toHaveCount(0)
    await expect(page.getByLabel('MMR relevance')).toHaveCount(0)
    const single = await submit(page, walkthrough.query)
    expect(single.config).toMatchObject({ mode: method, mmr_pool: null, mmr_relevance: 'cosine', mmr_lambda: 0.5 })
  }
  await mode.selectOption('hybrid')
  await expect(pool).toHaveValue('10')
  await expect(page.getByLabel('MMR relevance')).toHaveValue('cross_encoder')
  await page.getByLabel('Reranking').selectOption('off')
  const disabled = await submit(page, walkthrough.query)
  expect(disabled.config).toMatchObject({ rerank: false, mmr_pool: null, mmr_relevance: 'cosine', mmr_lambda: 0.5 })
  await page.getByLabel('Reranking').selectOption('on')
  await expect(page.getByLabel('MMR relevance')).toHaveValue('cross_encoder')
  // The previous cosine response belongs to a different request.
  await page.route('**/search', route => {
    return route.fulfill({ json: run })
  })
  await page.getByRole('button', { name: 'Run again' }).click()
  await expect(page.getByRole('alert')).toContainText('did not match')
})
