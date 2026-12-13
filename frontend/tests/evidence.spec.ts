import { expect, test } from '@playwright/test'
import { createHash } from 'node:crypto'
import complete from '../../tests/fixtures/comparisons/complete.json' with { type: 'json' }
import abstention from '../../tests/fixtures/comparisons/abstention.json' with { type: 'json' }
import manifest from '../../tests/fixtures/comparisons/sources/manifest.json' with { type: 'json' }

test('synthesis links focus the cited cells; Enter opens evidence and Escape returns focus', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Compare papers' }).click()
  const synthesis = page.getByRole('region', { name: 'Synthesis' })
  await expect(synthesis).toContainText(complete.synthesis[0].claim)
  const links = synthesis.getByRole('link')
  await expect(links).toHaveCount(2)
  for (const [i, id] of complete.synthesis[0].cell_ids.entries()) {
    const cell = complete.cells.find(c => c.cell_id === id)!
    const source = complete.evidence.find(e => e.block_id === cell.evidence_ids[0])!
    const trigger = page.getByRole('button', { name: cell.claim, exact: true })
    await links.nth(i).focus()
    await page.keyboard.press('Enter')
    await expect(trigger).toBeFocused()
    await page.keyboard.press('Enter')
    const dialog = page.getByRole('dialog', { name: 'Claim evidence' })
    await expect(dialog.getByRole('button', { name: 'Close' })).toBeFocused()
    await expect(dialog.locator('blockquote')).toHaveText(source.excerpt)
    await expect(dialog).toContainText(source.paper_version_id)
    await page.keyboard.press('Tab')
    const pdf = dialog.getByRole('link')
    await expect(pdf).toBeFocused()
    await expect(pdf).toHaveAttribute('href', '/' + source.source_link)
    await page.keyboard.press('Escape')
    await expect(dialog).toHaveCount(0)
    await expect(trigger).toBeFocused()
  }
})

test('a mobile two-paper comparison opens the correct page of the third fixture PDF', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  await page.getByRole('checkbox').nth(0).uncheck()
  await page.getByRole('checkbox').nth(2).check()
  await page.getByRole('button', { name: 'Compare papers' }).click()
  const claim = page.getByRole('button', { name: 'The generator reads the selected passage as plain text.' })
  await claim.click()
  const dialog = page.getByRole('dialog')
  const paper = manifest.papers.find(p => p.paper_version_id === 'nous-synthetic-retrieval-v1')!
  await expect(dialog).toContainText(paper.paper_version_id)
  await expect(dialog.locator('blockquote')).toHaveText('The generator reads the selected passage as plain text.')
  const link = dialog.getByRole('link', { name: /Open PDF at page 2/ })
  await expect(link).toHaveAttribute('href', '/' + paper.pdf.path + '#page=2')
  const response = await page.request.get((await link.getAttribute('href'))!)
  expect(response.headers()['content-type']).toBe('application/pdf')
  expect(createHash('sha256').update(await response.body()).digest('hex')).toBe(paper.pdf.pin.sha256)
  await dialog.getByRole('button', { name: 'Close' }).click()
  await expect(claim).toBeFocused()
  await expect(page.getByRole('region', { name: 'Synthesis' })).toHaveCount(0)
})

test('shows every cited passage and leaves missing-evidence cells as text', async ({ page }) => {
  const fixture = structuredClone(abstention)
  const first = fixture.cells[0]
  first.evidence_ids!.push(fixture.cells[1].evidence_ids![0])
  fixture.evidence.reverse()
  await page.route('**/comparisons', route => route.fulfill({ json: fixture }))
  await page.goto('/')
  await page.getByRole('button', { name: 'Compare papers' }).click()
  await expect(page.getByRole('cell').filter({ hasText: 'Insufficient evidence' }).getByRole('button')).toHaveCount(0)
  await page.getByRole('button', { name: first.claim!, exact: true }).click()
  await expect(page.getByRole('dialog').locator('blockquote')).toHaveText(first.evidence_ids!.map(
    id => fixture.evidence.find(e => e.block_id === id)!.excerpt))
})

for (const fault of ['cross-paper citation', 'wrong PDF', 'wrong span', 'unknown synthesis cell', 'ambiguous cell ID']) {
  test('rejects a comparison with ' + fault, async ({ page }) => {
    const fixture = structuredClone(complete)
    if (fault === 'cross-paper citation') fixture.cells[0].evidence_ids = fixture.cells.at(-1)!.evidence_ids
    if (fault === 'wrong span') fixture.evidence[0].span[1]++
    if (fault === 'wrong PDF') fixture.evidence[0].source_link = fixture.evidence.at(-1)!.source_link
    if (fault === 'unknown synthesis cell') fixture.synthesis[0].cell_ids = ['missing']
    if (fault === 'ambiguous cell ID') fixture.cells[1].cell_id = fixture.cells[0].cell_id
    await page.route('**/comparisons', route => route.fulfill({ json: fixture }))
    await page.goto('/')
    await page.getByRole('button', { name: 'Compare papers' }).click()
    await expect(page.getByRole('alert')).toContainText('invalid evidence or synthesis reference')
    await expect(page.getByRole('table')).toHaveCount(0)
  })
}
