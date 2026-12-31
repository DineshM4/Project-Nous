import { verifyExport } from './export'
import { expect, test } from '@playwright/test'

const origin = 'http://127.0.0.1:8175'

// Only the disposable private server uses this port. A failed assertion may
// leave the synchronous build running, so wait for its writer lock to clear.
test.afterEach(async ({ request }, info) => {
  if (process.env.NOUS_PRIVATE_TEST !== '1' || !info.tags.includes('@private')) return
  await expect.poll(async () => {
    const response = await request.get(origin + '/collections')
    if (response.status() === 409) return false
    expect(response.ok()).toBeTruthy()
    for (const row of await response.json()) {
      if (row.name !== 'Test library ' + info.testId || row.read_only) continue
      const removed = await request.delete(origin + '/collections/' + row.id)
      if (removed.status() === 409) return false
      expect(removed.ok()).toBeTruthy()
    }
    return true
  }, { timeout: 100_000 }).toBe(true)
})

test('private import, citations and rebuild with bge-base', { tag: '@private' }, async ({ page }) => {
  test.skip(process.env.NOUS_PRIVATE_TEST !== '1', 'Needs the local offline Docling and encoder assets')
  test.setTimeout(150_000)
  page.setDefaultTimeout(10000)
  const button = (name: string) => page.getByRole('button', { name, exact: true })
  async function build(action: string) {
    const reply = page.waitForResponse('**/collections/*/build', { timeout: 90_000 })
    await button(action).click()
    const response = await reply
    expect(response.status(), await response.text()).toBe(200)
    await expect(button('Explore collection →')).toBeVisible()
  }
  const external: string[] = []
  // Chrome opens its built-in PDF viewer locally when the reader mounts.
  const viewer = 'chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/index.html'
  page.on('request', r => {
    if (r.url() !== viewer && new URL(r.url()).origin !== origin) external.push(r.url())
  })
  await page.goto(origin)
  await button('Open Library').click()
  await expect(page.getByText('Import your first paper', { exact: true })).toBeVisible()
  await button('New collection').click()
  await page.getByLabel('Collection name').fill('Test library ' + test.info().testId)
  const encoder = page.locator('select[name=model]')
  await expect(encoder).toHaveValue('minilm')
  await encoder.selectOption('bge-base')
  await expect(page.locator('select[name=chunk_profile]')).toHaveValue('minilm')
  await button('Create collection').click()
  await expect(button('Build index')).toBeDisabled()
  for (const attempt of [1, 2]) {
    await button('Import paper').click()
    await page.locator('input[type=file]').setInputFiles('../tests/fixtures/corpus/synthetic.pdf')
    await button('Import PDF').click()
    await expect(page.getByRole('status')).toContainText(attempt === 1 ? 'Document imported' : 'Already in')
  }
  // Import records the original. Only a verified build appears in search.
  const catalog = () => page.request.get(origin + '/search/catalog').then(r => r.json())
  expect(await catalog()).toEqual([])
  await build('Build index')
  expect(await catalog()).toMatchObject([{ document_count: 1, modes: ['lexical', 'dense', 'hybrid'] }])
  await expect(page.getByText('bge-base embeddings · minilm tokenizer · Child cap 224 · Parent cap 768')).toBeVisible()
  await page.setViewportSize({ width: 320, height: 760 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await button('Inspect structure').click()
  await expect(page.locator('.structure details').first()).toBeVisible()
  await expect(page.locator('.structure')).toContainText('Chunk 1')
  await expect(page.locator('.shelf')).not.toContainText(/SHA-256|[a-f0-9]{32}/i)
  await button('Explore collection →').click()
  await expect(page.locator('#coverage')).toContainText('PDFs you added')
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption({ index: 1 })
  await page.getByRole('searchbox').fill('retrieval timing')
  const response = page.waitForResponse('**/search')
  await button('Search').click()
  const run = await (await response).json()
  expect(run.encoder.key).toBe('bge-base')
  expect(run.config).toMatchObject({ k: 5, context_tokens: 1024, mode: 'hybrid', dense_backend: 'qdrant-exact',
    document_ids: [run.results[0].document_id] })
  const link = page.getByRole('link', { name: /Open PDF at page/ }).first()
  await expect(link).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.setViewportSize({ width: 1100, height: 800 })
  await link.click()
  const pdf = page.locator('iframe')
  await expect(pdf).toHaveAttribute('src', /\/search\/pdf\/.+#page=\d+/)
  const url = new URL((await pdf.getAttribute('src'))!, page.url()).href
  expect(url).toContain('/search/pdf/' + run.config.bundle_alias + '/' + run.bundle_id)
  expect((await page.request.get(url)).headers()['content-type']).toBe('application/pdf')
  await button('Close PDF').click()
  await button('Inspect in Lab →').click()
  await expect(page.locator('.hit').first()).toContainText(run.results[0].text)
  await expect(page.locator('.run-details .run-query')).toContainText(run.config.query)
  await verifyExport(page, run)
  // A plausible but shifted private citation must never replace the verified run.
  await page.route('**/search', async route => {
    const data = await (await route.fetch()).json()
    const span = data.context.evidence[0].locator.spans[0]
    span.start++
    span.end++
    await route.fulfill({ json: data })
  }, { times: 1 })
  await page.getByRole('searchbox').press('Enter')
  await expect(page.getByRole('alert')).toContainText('did not match')
  await expect(page.locator('.run-details .run-query')).toContainText(run.config.query)
  await button('Library').click()
  await page.getByText('Index settings', { exact: true }).click()
  await page.locator('form[name=build] select[name=chunk_profile]').selectOption('bge-base')
  await page.locator('form[name=build] select[name=preset]').selectOption('sliding')
  await build('Rebuild')
  expect((await catalog())[0].bundle_id).not.toBe(run.bundle_id)
  await expect(page.locator('.shelf')).not.toContainText(/[a-f0-9]{32}/i)
  await expect(page.getByText('bge-base embeddings · bge-base tokenizer · Child cap 384 · Parent cap 1152')).toBeVisible()
  const stale = await page.request.post(origin + '/search', { data: run.config })
  expect(stale.status()).toBe(409)
  await button('Paper details for synthetic.pdf').click()
  page.once('dialog', dialog => dialog.dismiss())
  await button('Remove document').click()
  await expect(button('Remove document')).toBeVisible()
  page.on('dialog', dialog => dialog.accept())
  await button('Remove document').click()
  await expect(button('Build index')).toBeDisabled()
  expect((await page.request.get(url)).status()).toBe(409)
  await button('Collection actions').click()
  await button('Remove collection').click()
  await expect(page.getByText('Import your first paper', { exact: true })).toBeVisible()
  await page.reload()
  await expect(page.getByRole('alert')).toContainText('No search indexes')
  expect(external).toEqual([])
})

test('built-in collections are read-only in Library', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('searchbox')).toBeVisible()
  await page.getByRole('button', { name: 'Library', exact: true }).click()
  await expect(page.locator('.collection-meta').filter({ hasText: 'Read only' })).toBeVisible()
  const create = page.getByRole('button', { name: 'New collection' })
  await create.focus()
  await page.keyboard.press('Enter')
  await expect(page.getByRole('dialog', { name: 'New collection' })).toBeVisible()
  const encoder = page.locator('select[name=model]')
  await expect(encoder.locator('option')).toHaveText(['Lightweight (MiniLM)', 'Balanced (BGE-base)'])
  for (const key of ['minilm', 'bge-base']) {
    await encoder.selectOption(key)
    await expect(encoder).toHaveValue(key)
  }
  await page.getByLabel('Lexical only').check()
  await expect(encoder).toBeDisabled()
  await page.getByLabel('Lexical only').uncheck()
  await expect(encoder).toHaveValue('bge-base')
  await page.keyboard.press('Escape')
  await expect(create).toBeFocused()
  await expect(page.getByRole('button', { name: /Remove|Rebuild|Import PDF|Import paper|Collection actions|Build index/ })).toHaveCount(0)
})

for (const status of ['timeout', 'quota', 'provider_error', 'invalid_citation', 'supported', 'forged']) {
  test('Explore automatically handles ' + status + ' answer', async ({ page }) => {
    const [fixture] = await (await page.request.get('/search/catalog')).json()
    await page.route('**/search/catalog', route => route.fulfill({ json: [{ ...fixture, rewrite_available: true }] }))
    await page.goto('/')
    const calls: unknown[] = []
    await page.route('**/search', async route => {
      const body = route.request().postDataJSON()
      calls.push(body)
      // Never forward a provider opt-in, even if the developer has local credentials.
      const data = await (await route.fetch({ postData: { ...body, generate: false } })).json()
      if (body.generate) {
        data.config.generate = true
        const alpha = data.context.evidence.find((e: { text: string }) => e.text.includes('one hundred words'))
        const id = status === 'forged' ? 'a'.repeat(64) : alpha.id
        data.answer = { status: status === 'forged' ? 'supported' : status,
          claims: !['supported', 'forged'].includes(status) ? [] : [{ text: 'Alpha retrieves 100 words.', evidence_ids: [id] }],
          model: 'mock', prompt_version: 'test', estimated_input_tokens: 400, input_tokens: null, output_tokens: null }
      }
      await route.fulfill({ json: data })
    })
    const search = page.getByRole('searchbox')
    await expect(page.getByText(/Gemini receives your question/)).toBeVisible()
    await search.fill('training inference plain text passages')
    await search.press('Enter')
    await expect(page.getByText('Send to Google and answer')).toHaveCount(0)
    if (status === 'timeout') await expect(page.getByText(/Gemini timed out/)).toBeVisible()
    if (status === 'quota') await expect(page.getByText(/quota or rate limit/)).toBeVisible()
    if (status === 'provider_error') await expect(page.getByText(/could not answer/)).toBeVisible()
    if (status === 'invalid_citation') await expect(page.getByText(/could not be verified/)).toBeVisible()
    if (status === 'supported') {
      await expect(page.locator('.answer')).toContainText('Alpha retrieves 100 words.')
      await expect(page.locator('.answer')).toContainText('Check the passages')
      const citation = page.locator('.answer a')
      await citation.click()
      await expect(page.locator('iframe')).toHaveAttribute('src', /#page=1/)
      await expect(page.locator('section[id^=citation]')).toContainText('one hundred words')
      expect(page.context().pages()).toHaveLength(1)
      await expect(page.getByText('Evidence mapping')).toHaveCount(0)
      await page.getByRole('button', { name: 'Inspect in Lab →' }).click()
      await expect(page.locator('.answer')).toContainText('Alpha retrieves 100 words.')
      await expect(page.locator('.evidence article').filter({ hasText: 'Cited by claim 1' })).toContainText('one hundred words')
    }
    if (status === 'forged') {
      await expect(page.getByRole('alert')).toContainText('did not match')
      await expect(page.getByText('Alpha retrieves 100 words.', { exact: false })).toHaveCount(0)
    }
    if (!['forged', 'supported'].includes(status)) {
      const source = page.locator('.reading > article a')
      await expect(source).toBeVisible()
      await source.click()
      await expect(page.locator('iframe')).toHaveAttribute('src', /#page=/)
    }
    expect(calls).toEqual([expect.objectContaining({ generate: true, rewrite: false })])
  })
}

test('a retired collection keeps PDF access without a rebuild selector', async ({ page }) => {
  const id = 'a'.repeat(32)
  const doc = 'b'.repeat(64)
  const old = { id, name: 'Older collection', bundle_alias: 'u_' + id, status: 'retired', read_only: true,
    model: 'qwen3', preset: 'structure', member_count: 1, passage_count: 0, active_digest: 'c'.repeat(64),
    modes: [], dense_backends: [], last_error: 'Retired encoder. Create a new collection.' }
  await page.route('**/collections', r => r.fulfill({ json: [old] }))
  await page.route('**/collections/' + id, r => r.fulfill({ json: { ...old, members: [
    { document_id: doc, sha256: doc, source_kind: 'upload', reference: 'old.pdf', page_count: 1, size_bytes: 100,
      acquired_at: '2026-01-01T00:00:00Z', revision: null },
  ] } }))
  await page.goto('/')
  await page.getByRole('button', { name: 'Library', exact: true }).click()
  await expect(page.getByText('Retired encoder. Create a new collection.')).toBeVisible()
  await expect(page.getByRole('link', { name: /Open PDF/ })).toHaveAttribute('href',
    '/collections/' + id + '/documents/' + doc + '/source')
  await expect(page.getByRole('button', { name: /Remove|Rebuild|Build index|Import PDF|Import paper|Collection actions|Explore collection/ })).toHaveCount(0)
  await page.getByRole('button', { name: 'Paper details for old.pdf' }).click()
  await expect(page.getByRole('button', { name: 'Remove document' })).toHaveCount(0)
  await page.keyboard.press('Escape')
  await expect(page.locator('select[name=model]')).toHaveCount(1)
  await expect(page.locator('select[name=model]')).toHaveValue('minilm')
})

test('private controls follow the current collection state', async ({ page }) => {
  const id = 'a'.repeat(32)
  const doc = 'b'.repeat(64)
  let status = 'empty'
  const card = () => ({
    id, bundle_alias: 'u_' + id, status, name: 'Synthetic', read_only: false,
    model: 'minilm', preset: 'structure', member_count: status === 'empty' ? 0 : 1,
    passage_count: status === 'ready' ? 2 : 0, active_digest: status === 'ready' ? 'c'.repeat(64) : null,
    modes: status === 'ready' ? ['lexical', 'dense', 'hybrid'] : [], dense_backends: status === 'ready' ? ['qdrant-exact', 'qdrant'] : [],
  })
  await page.route('**/collections', r => r.fulfill({ json: [card()] }))
  await page.route('**/collections/' + id, r => r.fulfill({ json: { ...card(), members: status === 'empty' ? [] : [
    { document_id: doc, sha256: doc, source_kind: 'upload', reference: 'test.pdf', page_count: 1, size_bytes: 100,
      acquired_at: '2026-01-01T00:00:00Z', revision: null },
  ] } }))
  await page.route('**/collections/' + id + '/build', r => {
    status = 'failed'
    return r.fulfill({ status: 503, json: { error: { code: 'memory_limit', request_id: 'test', message: 'SECRET' } } })
  })
  const button = (name: RegExp) => page.getByRole('button', { name })
  await page.goto('/')
  await button(/^Library$/).click()
  await expect(button(/Build index/)).toBeDisabled()
  await expect(button(/Inspect structure|Explore collection|Qdrant/)).toHaveCount(0)
  status = 'dirty'
  await button(/Refresh library/).click()
  await expect(button(/Inspect structure/)).toBeVisible()
  await expect(button(/Explore collection|Qdrant/)).toHaveCount(0)
  await button(/Build index/).click()
  await expect(page.getByRole('alert')).toContainText('Free memory')
  await expect(page.getByRole('alert')).not.toContainText('SECRET')
  await expect(button(/Retry build/)).toBeEnabled()
  await expect(button(/Explore collection|Qdrant/)).toHaveCount(0)
  status = 'building'
  await button(/Refresh library/).click()
  await expect(page.getByText(/Wait for the build/)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Papers', exact: true })).toHaveCount(0)
  await expect(button(/Import PDF|Import paper|Collection actions|Inspect structure|Build index|Remove|Explore collection|Qdrant/)).toHaveCount(0)
  status = 'ready'
  await button(/Refresh library/).click()
  await expect(button(/Explore collection/)).toBeEnabled()
  await expect(button(/Rebuild/)).toBeEnabled()
  await expect(button(/Enable Qdrant|Repair Qdrant/)).toHaveCount(0)
})
