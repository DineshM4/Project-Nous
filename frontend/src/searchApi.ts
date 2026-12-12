import { z } from 'zod'
import fixture from '../../tests/fixtures/comparisons/sources/manifest.json'
import { json } from './api'

const id = z.string().min(1)
const digest = z.string().regex(/^[a-f0-9]{64}$/)
const bundle = z.object({
  alias: id, bundle_id: digest, dataset_id: id,
  papers: z.array(z.object({ id, title: id })),
})
export type Bundle = z.infer<typeof bundle>

export async function loadCatalog(signal: AbortSignal) {
  const result = z.array(bundle).safeParse(await json('/search/catalog', { signal }))
  if (!result.success) throw new Error('The search catalog could not be read.')
  if (!result.data.length) throw new Error('No search indexes are ready. Build a lexical index and restart the service.')
  return result.data
}

const positive = z.int().positive()
const bytes = z.int().nonnegative()
const range = z.tuple([bytes, bytes])
const locator = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('pdf_page'), value: positive, revision: id, source_link: id,
    source_spans: z.array(z.object({
      native_block: bytes, start: bytes, end: positive, bbox: z.array(z.number()).length(4),
    })).min(1),
  }),
  z.object({
    kind: z.literal('dataset_record'), record_id: id, release: id.nullish(),
    fields: z.record(id, range).nullish(),
  }),
])
const hit = z.object({
  passage_id: id, document_id: id, dataset_id: id, rank: positive, score: z.number(),
  text: id, content_sha256: digest, locator, title: z.string().nullish(),
  attribution: z.union([id, z.object({
    title: id, authors: z.array(id), change_notice: id, copyright_notice: id.nullish(),
  })]),
  license: z.union([id, z.record(id, z.string().nullable())]), reuse: id,
})
const decision = z.object({
  rank: positive, passage_id: id, decision: z.enum(['supplied', 'over_budget', 'duplicate']),
  bytes_before: bytes, trial_bytes: bytes.nullable(), span: range.nullable(),
})
const config = z.object({
  bundle_id: id, query: id, document_ids: z.array(id).nullable(), mode: z.literal('lexical'),
  k: positive.max(50), context_bytes: z.int().min(13).max(32768),
})
const result = z.object({
  config, request_id: id, bundle_id: digest, dataset_id: id, results: z.array(hit).max(50),
  context: z.object({
    count_rule: z.literal('utf8-bytes-v1'), cap_bytes: positive, used_bytes: positive,
    serialized: id, supplied_ids: z.array(id), decisions: z.array(decision),
  }),
  retrieval_ms: z.number().nonnegative(), packing_ms: z.number().nonnegative(),
  generation: z.literal('not_run'), citation_validation: z.literal('not_run'),
})
export type Run = z.infer<typeof result>
export type Hit = z.infer<typeof hit>

function validSource(h: Hit, corpus: Bundle) {
  const loc = h.locator
  if (loc.kind === 'dataset_record') return !corpus.papers.length && loc.record_id === h.document_id
  if (loc.revision !== h.document_id || !corpus.papers.some(p => p.id === h.document_id)) return false
  const page = '#page=' + loc.value
  if (corpus.dataset_id === 'nous-fixture') {
    const pdf = fixture.papers.find(p => p.paper_version_id === loc.revision)?.pdf
    return pdf && loc.value <= pdf.pin.page_count && loc.source_link === pdf.path + page
  }
  return /^\d{4}\.\d{4,5}v\d+$/.test(loc.revision) &&
    loc.source_link === 'https://arxiv.org/pdf/' + loc.revision + page
}

function matches(run: Run, request: Run['config'], corpus: Bundle) {
  const { config: c, context: ctx, results } = run
  if (run.bundle_id !== corpus.bundle_id || run.dataset_id !== corpus.dataset_id ||
      c.bundle_id !== request.bundle_id || c.query !== request.query || c.k !== request.k ||
      JSON.stringify(c.document_ids) !== JSON.stringify(request.document_ids) ||
      c.context_bytes !== request.context_bytes || ctx.cap_bytes !== c.context_bytes ||
      results.length > c.k || ctx.decisions.length !== results.length ||
      ctx.used_bytes > ctx.cap_bytes || new TextEncoder().encode(ctx.serialized).length !== ctx.used_bytes) return false

  // Couple each decision to the exact hit before presenting it as evidence.
  let used = '{"blocks":[]}'.length
  const blocks: { id: string; span: [number, number]; text: string }[] = []
  const seen = new Set<string>()
  for (const [i, h] of results.entries()) {
    const d = ctx.decisions[i]
    if (h.rank !== i + 1 || d.rank !== h.rank || d.passage_id !== h.passage_id ||
        h.dataset_id !== run.dataset_id || (c.document_ids && !c.document_ids.includes(h.document_id)) ||
        !validSource(h, corpus) || d.bytes_before !== used ||
        (d.decision === 'duplicate') !== seen.has(h.passage_id)) return false
    seen.add(h.passage_id)
    if (d.decision === 'supplied') {
      if (!d.trial_bytes || d.trial_bytes <= used || d.trial_bytes > ctx.cap_bytes ||
          !d.span || d.span[0] !== 0 || d.span[1] !== Array.from(h.text).length) return false
      if (ctx.supplied_ids[blocks.length] !== h.passage_id) return false
      blocks.push({ id: h.passage_id, span: d.span, text: h.text })
      used = d.trial_bytes
    } else if (d.decision === 'duplicate') {
      if (d.span || d.trial_bytes !== null) return false
    } else if (d.span || !d.trial_bytes || d.trial_bytes <= ctx.cap_bytes) return false
  }
  return used === ctx.used_bytes && blocks.length === ctx.supplied_ids.length &&
    JSON.stringify({ blocks }) === ctx.serialized
}

export async function search(corpus: Bundle, request: Run['config'], signal: AbortSignal) {
  const parsed = result.safeParse(await json('/search', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
  }, {
    service_unavailable: 'Search is unavailable. Check the index and retry.',
    unknown_bundle: 'This corpus is unavailable. Reload to refresh the catalog.',
    invalid_request: 'Check the query, paper and limits.',
  }))
  if (!parsed.success || !matches(parsed.data, request, corpus)) {
    throw new Error('The search response did not match the request, source or context trace.')
  }
  return parsed.data
}
