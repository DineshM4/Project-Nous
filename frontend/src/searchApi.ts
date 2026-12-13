import { z } from 'zod'
import fixture from '../../tests/fixtures/comparisons/sources/manifest.json'
import { json } from './api'

const id = z.string().min(1)
const digest = z.string().regex(/^[a-f0-9]{64}$/)
const mode = z.enum(['lexical', 'dense', 'hybrid'])
const backend = z.enum(['numpy', 'qdrant-exact', 'qdrant'])
const bundle = z.object({
  dense_backends: z.array(backend),
  modes: z.array(mode).min(1),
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
  bundle_id: id, query: id, document_ids: z.array(id).nullable(), mode,
  dense_backend: backend.nullable(),
  component_depth: positive.max(100).nullable(), rrf_constant: positive.max(1000).nullable(),
  k: positive.max(50), context_bytes: z.int().min(13).max(32768),
})
const branch = z.array(z.object({
  passage_id: id, rank: positive, score: z.number(), contribution: z.number().positive().nullable(),
})).max(100)
const result = z.object({
  qdrant: z.object({ collection: z.string().regex(/^nous_[a-f0-9]{64}_[a-f0-9]{64}$/), exact: z.boolean(), ef: positive.nullable() }).nullable(),
  branches: z.strictObject({ lexical: branch.optional(), dense: branch.optional() }),
  timings_ms: z.record(id, z.number().nonnegative()),
  query_truncated: z.boolean(),
  encoder: z.looseObject({ model: id, revision: id, snapshot_sha256: digest, max_wordpieces: positive }).nullable(),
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

function validBranches(run: Run) {
  const { config: c, branches, encoder } = run
  const hybrid = c.mode === 'hybrid'
  const remote = c.dense_backend === 'qdrant' || c.dense_backend === 'qdrant-exact'
  if (remote !== !!run.qdrant || (run.qdrant &&
    (!run.qdrant.collection.startsWith('nous_' + run.bundle_id + '_') ||
      run.qdrant.exact !== (c.dense_backend === 'qdrant-exact') || run.qdrant.exact !== (run.qdrant.ef === null)))) return false
  if (!!branches.dense !== (c.mode !== 'lexical') || !!branches.lexical !== (c.mode !== 'dense') ||
      !!encoder !== !!branches.dense || (!encoder && run.query_truncated)) return false
  const scores = new Map<string, number>()
  for (const hits of Object.values(branches)) {
    if (!hits || hits.length > (c.component_depth ?? c.k)) return false
    const seen = new Set<string>()
    for (const [i, hit] of hits.entries()) {
      const key = hit.passage_id
      const expected = hybrid ? 1 / (c.rrf_constant! + i + 1) : null
      if (seen.has(key) || hit.rank !== i + 1 || hit.contribution !== expected ||
          (i && hits[i - 1].score < hit.score) ||
          (i && hits[i - 1].score === hit.score && hits[i - 1].passage_id > key)) return false
      seen.add(key)
      scores.set(key, (scores.get(key) ?? 0) + (expected ?? hit.score))
    }
  }
  const ranked = [...scores].sort(([a, x], [b, y]) => y - x || (a < b ? -1 : a === b ? 0 : 1))
  return run.results.length === Math.min(c.k, ranked.length) && run.results.every((h, i) =>
    h.passage_id === ranked[i][0] && Math.abs(h.score - ranked[i][1]) < 1e-12)
}

function matches(run: Run, request: Run['config'], corpus: Bundle) {
  const { config: c, context: ctx, results } = run
  if (run.bundle_id !== corpus.bundle_id || run.dataset_id !== corpus.dataset_id ||
      !corpus.modes.includes(c.mode) || c.mode !== request.mode || c.dense_backend !== request.dense_backend ||
      c.rrf_constant !== request.rrf_constant || c.component_depth !== request.component_depth ||
      !validBranches(run) || c.bundle_id !== request.bundle_id || c.query !== request.query || c.k !== request.k ||
      JSON.stringify(c.document_ids) !== JSON.stringify(request.document_ids) ||
      c.context_bytes !== request.context_bytes || ctx.cap_bytes !== c.context_bytes ||
      results.length > c.k || ctx.decisions.length !== results.length ||
      ctx.used_bytes > ctx.cap_bytes || new TextEncoder().encode(ctx.serialized).length !== ctx.used_bytes) return false

  // Couple each decision to the exact hit before presenting it as evidence.
  const encoder = new TextEncoder()
  let used = '{"blocks":[]}'.length
  const blocks: { id: string; span: [number, number]; text: string }[] = []
  const seen = new Set<string>()
  for (const [i, h] of results.entries()) {
    const d = ctx.decisions[i]
    if (h.rank !== i + 1 || d.rank !== h.rank || d.passage_id !== h.passage_id ||
        h.dataset_id !== run.dataset_id || (c.document_ids && !c.document_ids.includes(h.document_id)) ||
        !validSource(h, corpus) || d.bytes_before !== used ||
        (d.decision === 'duplicate') !== seen.has(h.passage_id)) return false
    if (d.decision === 'duplicate') {
      if (d.span || d.trial_bytes !== null) return false
      continue
    }
    seen.add(h.passage_id)
    const span: [number, number] = [0, Array.from(h.text).length]
    const block = { id: h.passage_id, span, text: h.text }
    const trial = used + encoder.encode(JSON.stringify(block)).length + (blocks.length ? 1 : 0)
    if (d.trial_bytes !== trial) return false
    if (trial <= ctx.cap_bytes) {
      if (d.decision !== 'supplied' || d.span?.[0] !== 0 || d.span[1] !== span[1] ||
          ctx.supplied_ids[blocks.length] !== h.passage_id) return false
      blocks.push(block)
      used = trial
    } else if (d.decision !== 'over_budget' || d.span) return false
  }
  return used === ctx.used_bytes && blocks.length === ctx.supplied_ids.length &&
    JSON.stringify({ blocks }) === ctx.serialized
}

export async function search(corpus: Bundle, request: Run['config'], signal: AbortSignal) {
  const parsed = result.safeParse(await json('/search', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
  }, {
    service_unavailable: request.dense_backend?.startsWith('qdrant')
      ? 'Qdrant search is unavailable. Select NumPy or verify the collection.'
      : 'Search is unavailable. Check the index and retry.',
    unsupported_backend: 'Mode unavailable. Refresh the catalog and try again.',
    unknown_bundle: 'This corpus is unavailable. Reload to refresh the catalog.',
    invalid_request: 'Check the query, limits and component depth. Depth must be at least k.',
  }))
  if (!parsed.success || !matches(parsed.data, request, corpus)) {
    throw new Error('The search response did not match the request, source or context trace.')
  }
  return parsed.data
}
