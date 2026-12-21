import { expect, test } from '@playwright/test'

const hash = '0'.repeat(64)
const metrics = (covered: boolean) => ({
  groups: [covered], group_recall: +covered, complete: covered,
  character_coverage: +covered, unique_chars: 5, repeated_fraction: 0, distinct_location_copies: 0,
})
function fixture() {
  const variants = ['structure-minilm', 'structure-bge-m3', 'fixed-minilm', 'sliding-minilm', 'semantic-minilm']
    .flatMap(build => ['hybrid/flat', 'hybrid/neighbors', 'hybrid/parent',
      ...(build.startsWith('structure-') ? ['dense/flat'] : []),
      ...(build === 'structure-minilm' ? ['lexical/flat', 'mmr/flat', 'rerank/flat'] : []),
    ].map(key => ({
      name: build + '/' + key, bundle_id: hash,
      latency: {count: 12, p50_ms: 3, p95_ms: 4},
      documents: {'recall@5': 1, 'ndcg@5': 1, 'rr@5': 1},
      trace: Array.from({length: 4}, (_, i) => ({
        branches: {lexical: [null], dense: [7], final: [null]}, packing_order: [1], indexed: [true], before: metrics(false), after: metrics(i === 1 && key === 'hybrid/neighbors'),
        tokens: 90, decisions: ['supplied'], additions: Number(key === 'hybrid/neighbors'), relevant_ranks: [1],
      })),
    })))
  return {version: 1, dataset: 'papers', provisional: true, split: 'development', papers: 6,
    manifest_sha256: hash, labels_sha256: hash, k: 5, cap: 1024, losses: [0, 0, 0, 0], variants}
}

test('paper comparison stays local and rejects incompatible, unredacted or inconsistent traces', async ({page}) => {
  await page.goto('/')
  const posts: string[] = []
  page.on('request', r => { if (r.method() === 'POST') posts.push(r.url()) })
  await page.getByText('Compare saved full-paper results').click()
  const section = page.locator('.paper-reports')
  await expect(section).toContainText('Read-only archive')
  await expect(section).toContainText('BGE-M3 is retired')
  await expect(section).not.toContainText(/eval\.(native|pilot|check_papers)/)
  const open = (value: unknown) => page.getByLabel('Full-paper summary').setInputFiles({
    name: 'paper.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(value)),
  })
  const good = fixture()
  await open(good)
  await expect(section).toContainText('Provisional pilot')
  await expect(section).toContainText('1 win')
  await expect(section).toContainText('Dense · #7')
  await page.getByLabel('Paper question').selectOption('1')
  await expect(section.locator('article').last()).toContainText('Group 1 covered')
  await page.getByLabel('Second variant').selectOption('structure-bge-m3/hybrid/flat')
  await expect(section).toContainText('Changed settings · encoder')
  await expect(section).toContainText('4 ties')
  const bad = fixture()
  bad.variants[0].trace[0].after.group_recall = 1
  for (const changed of [bad, {...good, split:'reserved'}, {...good, query:'private'}, {...good, variants:[]},
      {...good, variants: good.variants.map(() => good.variants[0])}]) {
    await open(changed)
    await expect(section.getByRole('alert')).toBeVisible()
    await expect(section.locator('article')).toHaveCount(0)
  }
  expect(posts).toEqual([])
})

test('compare checked reviewed splits and inspect insufficient controls', { tag: '@optional' }, async ({page}) => {
  const root = process.env.NOUS_REVIEWED_REPORTS
  test.skip(!root, 'requires local checked development and reserved summaries')
  await page.goto('/')
  await page.getByText('Compare saved full-paper results').click()
  const section = page.locator('.paper-reports')
  for (const split of ['development', 'reserved']) {
    await page.getByLabel('Full-paper summary').setInputFiles(root + '/' + split + '.json')
    await expect(section).toContainText('Reviewed · ' + split + ' · 6 papers')
    await expect(section).toContainText('9 answerable · 3 controls')
    await expect(page.getByLabel('Second variant')).toHaveValue('structure-bge-m3/hybrid/flat')
    const questions = page.getByLabel('Paper question')
    await expect(questions.locator('option')).toHaveCount(12)
    const controls = questions.locator('option').filter({hasText: 'control'})
    await expect(controls).toHaveCount(3)
    await questions.selectOption((await controls.first().getAttribute('value'))!)
    await expect(section.locator('article').last()).toContainText('Insufficient evidence control')
    await page.setViewportSize({width: 320, height: 760})
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  }
})

test('open the checked six-paper pilot at narrow width', { tag: '@optional' }, async ({page}) => {
  const file = process.env.NOUS_PAPER_SUMMARY
  test.skip(!file, 'requires a local checked pilot summary')
  await page.goto('/')
  await page.getByText('Compare saved full-paper results').click()
  await page.getByLabel('Full-paper summary').setInputFiles(file!)
  await expect(page.locator('.paper-reports')).toContainText('Provisional pilot · development · 6 papers')
  await expect(page.locator('.paper-reports article')).toHaveCount(2)
  await page.getByLabel('Paper question').selectOption('2')
  await page.getByLabel('Second variant').selectOption('structure-minilm/mmr/flat')
  const second = page.locator('.paper-reports article').last()
  await expect(second).toContainText('BM25 · #8')
  await expect(second).toContainText('Dense · #17')
  await expect(second).toContainText('Final · #4')
  await expect(second.locator('li').nth(3)).toHaveText('over budget')
  await page.setViewportSize({width:320, height:760})
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
})

test('separate shared inputs, native pipelines and evidence budgets', { tag: '@optional' }, async ({page}) => {
  const root = process.env.NOUS_NATIVE_REPORTS
  test.skip(!root, 'requires local Phase 7B summaries')
  await page.goto('/')
  await page.getByText('Compare saved full-paper results').click()
  const section = page.locator('.paper-reports')
  for (const split of ['development', 'reserved']) {
    await page.getByLabel('Full-paper summary').setInputFiles(root + '/' + split + '/summary.json')
    await expect(section).toContainText('Reviewed · ' + split)
    await expect(section).toContainText('Encoder only')
    if (split === 'reserved') await expect(section).toContainText('Previously inspected')
    const second = page.getByLabel('Second variant')
    await second.selectOption('bge-structure-512/bge-m3/hybrid/flat/1024')
    await expect(section).toContainText('Model-native pipelines')
    await page.getByLabel('First variant').selectOption('mini-structure-224/bge-m3/hybrid/flat/1024')
    await expect(section).toContainText('Changed settings · chunking')
    await second.selectOption('bge-structure-512/bge-m3/hybrid/parent/2048')
    await expect(section).toContainText('chunking, expansion, evidence budget')
    await page.setViewportSize({width: 320, height: 760})
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  }
})
