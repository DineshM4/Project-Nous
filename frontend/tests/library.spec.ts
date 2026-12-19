import { expect, test } from '@playwright/test'

test('empty start through private source, rebuild and confirmed deletion', async ({ page }) => {
  test.skip(process.env.NOUS_PRIVATE_TEST !== '1', 'Needs the local offline Docling and BGE-M3 assets')
  test.setTimeout(150_000)
  page.setDefaultTimeout(10000)
  const button = (name: string) => page.getByRole('button', { name, exact: true })
  const origin = 'http://127.0.0.1:8175'
  const external: string[] = []
  page.on('request', r => { if (new URL(r.url()).origin !== origin) external.push(r.url()) })
  await page.goto(origin)
  await button('Open Library').click()
  await expect(page.getByText('Import your first paper', { exact: true })).toBeVisible()
  await page.getByLabel('Collection name').fill('Reading list')
  await expect(page.locator('select[name=model]')).toHaveValue('bge-m3')
  await button('Create collection').click()
  await expect(button('Build index')).toBeDisabled()
  for (const attempt of [1, 2]) {
    await page.locator('input[type=file]').setInputFiles('../tests/fixtures/corpus/synthetic.pdf')
    await button('Import PDF').click()
    await expect(page.getByRole('status')).toContainText(attempt === 1 ? 'Document imported' : 'Already in')
  }
  await button('Build index').click()
  await expect(button('Explore collection →')).toBeVisible({ timeout: 90000 })
  await expect(page.getByText('bge-m3 tokens · Child cap 512 · Parent cap 1536')).toBeVisible()
  await page.setViewportSize({ width: 320, height: 760 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await button('Inspect structure').click()
  await expect(page.locator('.structure details').first()).toBeVisible()
  await expect(page.locator('.structure')).toContainText('Chunk 1')
  await button('Explore collection →').click()
  await expect(page.getByText('Hybrid · NumPy exact')).toBeVisible()
  await page.getByRole('combobox', { name: 'Paper', exact: true }).selectOption({ index: 1 })
  await page.getByRole('searchbox').fill('retrieval timing')
  const response = page.waitForResponse('**/search')
  await button('Search').click()
  const run = await (await response).json()
  expect(run.config).toMatchObject({ k: 5, context_tokens: 1024, mode: 'hybrid', dense_backend: 'numpy',
    document_ids: [run.results[0].document_id] })
  const link = page.getByRole('link', { name: /Open private PDF at page/ }).first()
  await expect(link).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  await page.setViewportSize({ width: 1100, height: 800 })
  const popup = page.waitForEvent('popup')
  await link.click()
  const pdf = await popup
  await expect(pdf).toHaveURL(/\/source#page=\d+$/)
  const url = pdf.url()
  expect((await page.request.get(url)).headers()['content-type']).toBe('application/pdf')
  await pdf.close()
  await button('Inspect in Lab →').click()
  await expect(page.locator('.hit').first()).toContainText(run.results[0].text)
  await expect(page.locator('.run-details')).toContainText(run.request_id)
  await button('Library').click()
  await page.locator('form[name=build] select[name=preset]').selectOption('sliding')
  await button('Rebuild').click()
  await expect(button('Explore collection →')).toBeVisible({ timeout: 30000 })
  await expect(page.getByText(/Active build/)).not.toContainText(run.bundle_id)
  const stale = await page.request.post(origin + '/search', { data: run.config })
  expect(stale.status()).toBe(409)
  page.once('dialog', dialog => dialog.dismiss())
  await button('Remove document').click()
  await expect(button('Remove document')).toBeVisible()
  page.on('dialog', dialog => dialog.accept())
  await button('Remove document').click()
  await expect(button('Build index')).toBeDisabled()
  expect((await page.request.get(url)).status()).toBe(404)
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
  await expect(page.getByText(/Read-only benchmark/)).toBeVisible()
  await expect(page.getByRole('button', { name: /Remove|Rebuild|Import PDF/ })).toHaveCount(0)
})

for (const status of ['timeout', 'supported', 'forged']) {
  test('Explore opt-in validates a new run with ' + status + ' answer', async ({ page }) => {
    await page.goto('/')
    await page.getByRole('button', { name: 'Explore', exact: true }).click()
    const calls: unknown[] = []
    await page.route('**/search', async route => {
      const body = route.request().postDataJSON()
      calls.push(body)
      // Never forward a provider opt-in, even if the developer has local credentials.
      const data = await (await route.fetch({ postData: { ...body, generate: false } })).json()
      if (body.generate) {
        data.config.generate = true
        const id = status === 'forged' ? 'a'.repeat(64) : data.context.evidence[0].id
        data.answer = { status: status === 'forged' ? 'supported' : status,
          claims: status === 'timeout' ? [] : [{ text: 'A cited claim', evidence_ids: [id] }],
          model: 'mock', prompt_version: 'test', estimated_input_tokens: 400, input_tokens: null, output_tokens: null }
      }
      await route.fulfill({ json: data })
    })
    const search = page.getByRole('searchbox')
    await search.fill('retrieval')
    await search.press('Enter')
    await expect(page.getByText(/sends its question and selected evidence to Google/)).toBeVisible({ timeout: 30_000 })
    expect(calls).toHaveLength(1)
    await page.getByRole('button', { name: 'Send to Google and answer' }).click()
    if (status === 'timeout') await expect(page.getByText(/answer request timed out/)).toBeVisible()
    if (status === 'supported') {
      const citation = page.getByRole('link', { name: '[1]' })
      await citation.click()
      await expect(page.locator('article:target')).toHaveCount(1)
    }
    if (status === 'forged') {
      await expect(page.getByRole('alert')).toContainText('did not match')
      await expect(page.getByText('A cited claim')).toHaveCount(0)
    }
    await expect(page.locator('.evidence article').first()).toBeVisible()
    expect(calls).toEqual([expect.objectContaining({ generate: false }), { ...(calls[0] as object), generate: true }])
  })
}
