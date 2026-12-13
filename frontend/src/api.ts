import { z } from 'zod'

export const dimensions = {
  retrieval_timing: ['Retrieval timing', 'When does retrieval happen?'],
  retrieval_unit: ['Retrieval unit', 'What does the method retrieve?'],
  evidence_use: ['Evidence use', 'How is retrieved material used?'],
  training_requirements: ['Training requirements', 'What must be trained or adapted?'],
} as const
export type Dimension = keyof typeof dimensions
export const dimensionIds = Object.keys(dimensions) as Dimension[]

const paper = z.object({
  paper_version_id: z.string(), title: z.string(),
  source_path: z.string().regex(/^tests\/fixtures\/(?:[\w-]+\/)*[\w-]+\.pdf$/),
  page_count: z.number().int().positive(),
})
export type Paper = z.infer<typeof paper>
const library = z.object({ mode: z.literal('fixture'), papers: z.array(paper).min(2) })
const cell = z.object({
  cell_id: z.string(), paper_version_id: z.string(), dimension_id: z.enum(dimensionIds),
}).and(z.discriminatedUnion('status', [
  z.object({ status: z.literal('supported'), claim: z.string().min(1), evidence_ids: z.array(z.string()).min(1) }),
  z.object({ status: z.literal('insufficient_evidence'), reason: z.string().min(1) }),
]))
const evidence = z.object({
  span: z.tuple([z.int().nonnegative(), z.int().positive()]),
  block_id: z.string().min(1), paper_version_id: z.string(), excerpt: z.string().min(1),
  locator: z.object({ kind: z.literal('pdf_page'), value: z.number().int().positive() }),
  source_link: z.string(),
})
const matrix = z.object({
  evidence: z.array(evidence),
  synthesis: z.array(z.object({ claim: z.string().min(1), cell_ids: z.array(z.string()).min(1) })).nullish(),
  schema_version: z.literal(1), error: z.never().optional(), paper_version_ids: z.array(z.string()), cells: z.array(cell),
})
export type Matrix = z.infer<typeof matrix>

const errors: Record<string, string> = {
  invalid_request: 'Choose two or three distinct papers from the library.',
  rate_limited: 'Too many requests. Wait a moment and try again.',
  provider_timeout: 'The comparison timed out. Try again.',
  provider_refusal: 'The provider declined this comparison.',
  provider_failure: 'The provider could not complete this comparison. Try again.',
  invalid_model_output: 'The response failed validation. Try the comparison again.',
  service_unavailable: 'The paper index is unavailable. Check the fixture service and try again.',
}
const envelope = z.object({ error: z.object({ code: z.string(), request_id: z.string() }) })

export async function json(path: string, init: RequestInit, messages = errors) {
  const response = await fetch(path, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const problem = envelope.safeParse(body)
    if (problem.success) {
      const { code, request_id } = problem.data.error
      throw new Error((messages[code] ?? 'The request failed.') + ' Request ID: ' + request_id)
    }
    throw new Error('The service returned HTTP ' + response.status + '. Try again.')
  }
  return body
}

export async function loadPapers(signal: AbortSignal) {
  const result = library.safeParse(await json('/papers', { signal }))
  if (!result.success) throw new Error('The library response could not be read.')
  return result.data.papers
}

function verifyReferences(data: Matrix, papers: Paper[]) {
  const cells = new Map(data.cells.map(cell => [cell.cell_id, cell]))
  const sources = new Map(data.evidence.map(record => [record.block_id, record]))
  const validSources = data.evidence.every(record => {
    const paper = papers.find(p => p.paper_version_id === record.paper_version_id)
    return paper && record.span[1] - record.span[0] === Array.from(record.excerpt).length
      && record.locator.value <= paper.page_count
      && record.source_link === paper.source_path + '#page=' + record.locator.value
  })
  const validCells = data.cells.every(cell => cell.status !== 'supported' ||
    cell.evidence_ids.every(ref => sources.get(ref)?.paper_version_id === cell.paper_version_id))
  const validSynthesis = data.synthesis?.every(claim =>
    claim.cell_ids.every(id => cells.get(id)?.status === 'supported')) ?? true
  if (cells.size !== data.cells.length || sources.size !== data.evidence.length ||
      !validSources || !validCells || !validSynthesis) {
    throw new Error('The comparison contains an invalid evidence or synthesis reference.')
  }
}

export async function compare(papers: Paper[], signal: AbortSignal) {
  const ids = papers.map(p => p.paper_version_id)
  const result = matrix.safeParse(await json('/comparisons', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paper_version_ids: ids }),
  }))
  if (result.success) {
    const data = result.data
    const pairs = new Set(data.cells.map(c => JSON.stringify([c.paper_version_id, c.dimension_id])))
    if (data.paper_version_ids.length === ids.length && ids.every(id => data.paper_version_ids.includes(id))
      && data.cells.length === ids.length * dimensionIds.length
      && ids.every(id => dimensionIds.every(dim => pairs.has(JSON.stringify([id, dim]))))) {
      verifyReferences(data, papers)
      return data
    }
  }
  throw new Error('The response did not contain a complete matrix for the selected papers.')
}
