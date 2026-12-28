import { z } from 'zod'
import fixture from '../../tests/fixtures/search/manifest.json'

export class StaleBundle extends Error {}

const envelope = z.object({ error: z.object({ code: z.string(), request_id: z.string() }) })

async function json(path: string, init: RequestInit, messages: Record<string, string> = {}) {
  const response = await fetch(path, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const problem = envelope.safeParse(body)
    if (problem.success) {
      const { code, request_id } = problem.data.error
      const Failure = ['stale_bundle', 'retired_encoder'].includes(code) ? StaleBundle : Error
      throw new Failure((messages[code] ?? 'The request failed.') + ' Request ID: ' + request_id)
    }
    throw new Error('The service returned HTTP ' + response.status + '. Try again.')
  }
  return body
}

const id = z.string().min(1)
const digest = z.string().regex(/^[a-f0-9]{64}$/)
const mode = z.enum(['lexical', 'dense', 'hybrid'])
const backend = z.enum(['qdrant-exact', 'qdrant'])
export const vectorMessages = {
  encoder_unavailable: 'Verify the local encoder files and restart.',
  migration_required: 'Migrate this index to local Qdrant to enable dense and hybrid search.',
  qdrant_unavailable: 'Local Qdrant is unavailable. Check the service and client.',
  collection_missing: 'The Qdrant collection is missing. Restore a verified backup or rebuild.',
  vector_stale: 'Qdrant verification failed. Check the build and restore or rebuild it.',
}
const vectorError = z.enum(Object.keys(vectorMessages) as (keyof typeof vectorMessages)[]).nullish()
const bundle = z.object({
  rewrite_available: z.boolean().optional(), vector_error: vectorError,
  dense_backends: z.array(backend), name: id.optional(), encoder: id.nullish(),
  modes: z.array(mode).min(1),
  bundle_alias: id, bundle_id: digest, dataset_id: id,
  approved_count: z.int().positive().optional(),
  document_count: z.int().positive(), passage_count: z.int().positive(),
  papers: z.array(z.object({ id, title: id })),
})
export type Bundle = z.infer<typeof bundle>

export async function loadCatalog(signal: AbortSignal) {
  const result = z.array(bundle).safeParse(await json('/search/catalog', { signal, cache: 'no-store' }))
  if (!result.success) throw new Error('The search catalog could not be read.')
  if (!result.data.length) throw new Error('No search indexes are ready. Waiting for an available collection.')
  return result.data
}

const positive = z.int().positive()
const offset = z.int().nonnegative()
const range = z.tuple([offset, offset])
const locator = z.discriminatedUnion('kind', [
  z.object({
    kind: z.literal('pdf_slices'), revision: digest,
    spans: z.array(z.object({
      element_id: digest, start: offset, end: positive,
      locations: z.array(z.object({
        page: positive.nullable(), precision: z.enum(['span', 'element', 'page', 'document']),
        origin: z.enum(['TOPLEFT', 'BOTTOMLEFT']).nullable(), bbox: z.array(z.number()).length(4).nullable(),
        parser_span: z.tuple([z.int(), z.int()]).nullable(), normalized_span: range.nullable(),
        basis: z.enum(['orig', 'unknown']),
      })).min(1),
    })).min(1),
  }),
  z.object({
    kind: z.literal('pdf_page'), value: positive, revision: id, source_link: id,
    element_id: id.optional(), element_range: range.optional(),
    source_spans: z.array(z.object({
      native_block: offset, start: offset, end: positive, bbox: z.array(z.number()).length(4),
    })).min(1),
  }),
  z.object({
    kind: z.literal('dataset_record'), record_id: id, release: id.nullish(),
    element_id: id.optional(), element_range: range.optional(),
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
const slice = z.object({ element_id: id, start: offset, end: positive }).refine(s => s.start < s.end)
const attempt = z.object({
  proposal: z.enum(['core', 'parent', 'neighbors', 'previous', 'next']),
  reason: z.enum(['supplied', 'duplicate', 'overlap', 'expanded', 'reduced', 'over_budget',
    'missing_parent', 'missing_neighbor', 'counter_unavailable']),
  tokens_before: positive.nullable(), trial_tokens: positive.nullable(), added: z.array(slice),
})
const decision = z.object({
  rank: positive, passage_id: id, spans: z.array(slice).min(1),
  decision: z.enum(['supplied', 'over_budget', 'duplicate', 'overlap', 'counter_unavailable']),
  evidence_id: digest.nullable(), duplicate_of: id.nullable(), attempts: z.array(attempt).min(1).max(5),
})
const evidence = z.object({
  id: digest, document_id: id, revision: id, extraction_id: digest, text: id, locator,
  spans: z.array(slice).min(1), match_ids: z.array(id).min(1), context_only: z.array(slice), section_paths: z.array(z.array(id)),
})
const config = z.object({
  generate: z.boolean(), rewrite: z.boolean(),
  bundle_alias: id, expected_bundle_id: digest.nullish(), query: id, document_ids: z.array(id).nullable(), mode,
  dense_backend: backend.nullable(), rerank: z.boolean(),
  component_depth: positive.max(100).nullable(), rrf_constant: positive.max(1000).nullable(),
  k: positive.max(50), context_tokens: z.int().min(10).max(32768),
  expansion: z.enum(['flat', 'neighbors', 'parent']), mmr_lambda: z.number().min(0).max(1).nullable(),
})
const branch = z.array(z.object({
  passage_id: id, rank: positive, score: z.number(), contribution: z.number().positive().nullable(),
})).max(100)
const answer = z.strictObject({
  status: z.enum(['supported', 'partial', 'insufficient', 'no_evidence', 'missing_key', 'unavailable',
    'timeout', 'quota', 'provider_error', 'limit', 'malformed', 'invalid_citation']),
  claims: z.array(z.strictObject({ text: z.string().trim().min(1).max(800), evidence_ids: z.array(digest).min(1).max(8) })).max(8),
  model: id, prompt_version: id, estimated_input_tokens: offset.nullable(),
  input_tokens: offset.nullable(), output_tokens: offset.nullable(),
})
const rewrite = z.strictObject({
  requested: z.boolean(), applied: z.boolean(), status: z.enum(['disabled', 'unchanged', 'applied', 'fallback']),
  effective_query: id.refine(q => q.trim() === q && Array.from(q).length <= 1024),
  model: id.nullable(), prompt_version: id.nullable(), latency_ms: z.number().nonnegative(),
  reason: z.enum(['missing_key', 'unavailable', 'timeout', 'quota', 'provider_error', 'malformed',
    'limit', 'input_too_long', 'pair_too_long']).nullable(), signature: digest.nullable(),
})
const result = z.object({
  rewrite,
  answer: answer.nullable(),
  mmr: z.array(id).nullable(),
  reranker: z.object({
    key: id, model: id, revision: id, snapshot_sha256: digest, activation: z.literal('identity'),
    device: id, batch_size: positive, max_wordpieces: positive, pool_size: positive.max(50),
    movements: z.array(z.object({
      passage_id: id, before_rank: positive, after_rank: positive, displacement: z.int(),
      retrieval_score: z.number(), score: z.number(),
    })).max(50),
  }).nullable(),
  qdrant: z.object({ collection: z.string().regex(/^nous_[a-f0-9]{64}_[a-f0-9]{64}$/), exact: z.boolean(), ef: positive.nullable() }).nullable(),
  branches: z.strictObject({ lexical: branch.optional(), dense: branch.optional() }),
  timings_ms: z.record(id, z.number().nonnegative()),
  query_truncated: z.boolean(),
  encoder: z.looseObject({ model: id, revision: id, snapshot_sha256: digest, max_wordpieces: positive }).nullable(),
  config, request_id: id, bundle_id: digest, dataset_id: id, results: z.array(hit).max(50),
  context: z.object({
    status: z.enum(['packed', 'counter_unavailable']), count_rule: z.literal('minilm-json-specials-v1'),
    counter_revision: id, counter_sha256: digest, cap_tokens: positive, used_tokens: positive.nullable(),
    serialized: id.nullable(), supplied_ids: z.array(id), decisions: z.array(decision), evidence: z.array(evidence),
  }),
  retrieval_ms: z.number().nonnegative(), packing_ms: z.number().nonnegative(),
})
export type Run = z.infer<typeof result>
export type Hit = z.infer<typeof hit>

function validSource(h: Pick<Hit, 'document_id' | 'locator' | 'text'>, corpus: Bundle) {
  const loc = h.locator
  if (loc.kind === 'pdf_slices') {
    return /^u_[0-9a-f]{32}$/.test(corpus.bundle_alias) && corpus.dataset_id === corpus.bundle_alias &&
      digest.safeParse(h.document_id).success && corpus.papers.some(p => p.id === h.document_id) &&
      loc.spans.every(s => s.start < s.end) &&
      loc.spans.reduce((n, s) => n + s.end - s.start, loc.spans.length - 1) === Array.from(h.text).length
  }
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
  if (remote !== (c.mode !== 'lexical') || (c.mmr_lambda !== null) !== ('mmr_fetch' in run.timings_ms)) return false
  if (remote !== !!run.qdrant || (run.qdrant &&
    (!run.qdrant.collection.startsWith('nous_' + run.bundle_id + '_') ||
      run.qdrant.exact !== (c.dense_backend === 'qdrant-exact') || run.qdrant.exact !== (run.qdrant.ef === null)))) return false
  if (!!branches.dense !== (c.mode !== 'lexical') || !!branches.lexical !== (c.mode !== 'dense') ||
      !!encoder !== (!!branches.dense || c.mmr_lambda !== null) || (!encoder && run.query_truncated)) return false
  // Validate trace links. The ranker owns scoring, fusion and tie breaking.
  const pool = c.rerank ? Math.max(20, c.k) : c.k
  if (c.rerank !== !!run.reranker || c.rerank !== ('rerank' in run.timings_ms) ||
      (hybrid && (c.component_depth ?? 0) < pool)) return false
  const candidates = new Set<string>()
  for (const list of Object.values(branches)) {
    if (!list || list.length > (c.component_depth ?? pool)) return false
    if (new Set(list.map(h => h.passage_id)).size !== list.length) return false
    for (const [i, hit] of list.entries()) {
      if (hit.rank !== i + 1 || (hit.contribution !== null) !== hybrid) return false
      candidates.add(hit.passage_id)
    }
  }
  if (run.results.length !== Math.min(c.k, candidates.size)) return false
  if (!run.reranker) return run.results.every(h => candidates.delete(h.passage_id))
  const { movements, pool_size } = run.reranker
  if (pool_size !== pool || movements.length !== Math.min(pool, candidates.size) ||
      new Set(movements.map(m => m.before_rank)).size !== movements.length) return false
  return movements.every((m, i) => {
    const prev = movements[i - 1]
    const hit = run.results[i]
    return candidates.delete(m.passage_id) && m.after_rank === i + 1 && m.before_rank <= movements.length &&
      m.displacement === m.before_rank - m.after_rank &&
      (!prev || prev.score > m.score || (prev.score === m.score && prev.before_rank < m.before_rank)) &&
      (!hit || (hit.passage_id === m.passage_id && hit.score === m.score))
  })
}

function matches(run: Run, request: Run['config'], corpus: Bundle) {
  const { config } = run
  // The request selects an alias. The response must also match the catalog's snapshot digest.
  if (config.expected_bundle_id !== corpus.bundle_id || config.bundle_alias !== request.bundle_alias || config.bundle_alias !== corpus.bundle_alias ||
      run.bundle_id !== corpus.bundle_id ||
      run.dataset_id !== corpus.dataset_id || !corpus.modes.includes(config.mode)) return false
  if (config.query !== request.query || config.k !== request.k || config.context_tokens !== request.context_tokens ||
      config.expansion !== request.expansion || config.mmr_lambda !== request.mmr_lambda ||
      JSON.stringify(config.document_ids) !== JSON.stringify(request.document_ids)) return false
  if (config.dense_backend && !corpus.dense_backends.includes(config.dense_backend)) return false
  if (config.mode !== request.mode || config.dense_backend !== request.dense_backend || config.rerank !== request.rerank ||
      config.rrf_constant !== request.rrf_constant || config.component_depth !== request.component_depth) return false
  if (config.generate !== request.generate || !!run.answer !== config.generate) return false
  const r = run.rewrite
  if (config.rewrite !== request.rewrite || r.requested !== config.rewrite ||
      r.requested !== (r.status !== 'disabled') || r.requested !== !!r.signature ||
      r.requested !== !!r.model || r.requested !== !!r.prompt_version ||
      r.applied !== (r.status === 'applied') || r.applied !== (r.effective_query !== config.query) ||
      (r.status === 'fallback') !== !!r.reason || (!r.requested && r.latency_ms !== 0)) return false
  if (run.answer) {
    const { claims, status } = run.answer
    const ids = new Set(run.context.evidence.map(e => e.id))
    if (['supported', 'partial'].includes(status) !== !!claims.length || claims.some(c =>
      new Set(c.evidence_ids).size !== c.evidence_ids.length || c.evidence_ids.some(key => !ids.has(key)))) return false
  }
  return validBranches(run) && validContext(run, corpus)
}

function sameSlices(a: z.infer<typeof slice>[], b: z.infer<typeof slice>[]) {
  return a.length === b.length && a.every((s, i) => s.element_id === b[i].element_id &&
    s.start === b[i].start && s.end === b[i].end)
}

function validContext(run: Run, corpus: Bundle) {
  const { config, context, results } = run
  const { decisions, evidence, supplied_ids, used_tokens, cap_tokens } = context
  const order = run.mmr ?? results.map(h => h.passage_id)
  const steps = new Map(decisions.map(d => [d.passage_id, d]))
  if (results.length > config.k || decisions.length !== results.length || cap_tokens !== config.context_tokens ||
      (config.mmr_lambda !== null) !== !!run.mmr || !!run.mmr !== ('mmr' in run.timings_ms) ||
      order.length !== results.length || new Set(order).size !== results.length || order.some(k => !steps.has(k))) return false
  for (const [i, h] of results.entries()) {
    const d = decisions[i]
    if (h.rank !== i + 1 || d.rank !== h.rank || d.passage_id !== h.passage_id ||
        h.dataset_id !== run.dataset_id || (config.document_ids && !config.document_ids.includes(h.document_id)) ||
        (h.locator.kind === 'pdf_slices' && !sameSlices(d.spans, h.locator.spans)) ||
        !validSource(h, corpus) || d.attempts[0].proposal !== 'core' || d.attempts[0].reason !== d.decision ||
        (!!d.evidence_id !== ['supplied', 'overlap'].includes(d.decision)) ||
        (d.decision === 'duplicate' ? !steps.has(d.duplicate_of ?? '') : d.duplicate_of !== null)) return false
  }
  if (context.status === 'counter_unavailable') {
    return used_tokens === null && context.serialized === null && !supplied_ids.length && !evidence.length &&
      decisions.every(d => d.decision === 'counter_unavailable')
  }
  const selected = order.filter(k => steps.get(k)!.evidence_id)
  if (JSON.stringify(selected) !== JSON.stringify(supplied_ids) ||
      new Set(evidence.map(e => e.id)).size !== evidence.length) return false
  const linked = new Set(selected)
  for (const e of evidence) {
    if (!validSource(e, corpus)) return false
    if (e.locator.kind === 'pdf_page' && e.revision !== e.locator.revision) return false
    if (e.locator.kind === 'pdf_slices' && (e.revision !== e.locator.revision ||
        !sameSlices(e.spans, e.locator.spans))) return false
    for (const key of e.match_ids) {
      const d = steps.get(key)
      const hit = d && results[d.rank - 1]
      if (hit?.locator.kind === 'pdf_slices' && hit.locator.revision !== e.revision) return false
      if (!linked.delete(key) || d?.evidence_id !== e.id || results[d.rank - 1].document_id !== e.document_id ||
          !d.spans.every(s => e.spans.some(t => t.element_id === s.element_id && t.start <= s.start && s.end <= t.end))) return false
    }
  }
  // Verify the server's committed counts and links without reproducing tokenization or packing.
  const cores = order.map(k => steps.get(k)!.attempts[0])
  const expansions = selected.flatMap(k => steps.get(k)!.attempts.slice(1))
  let used = 10
  for (const a of [...cores, ...expansions]) {
    if (a.tokens_before !== used) return false
    if (a.reason === 'over_budget') {
      if (a.trial_tokens === null || a.trial_tokens <= cap_tokens) return false
    } else if (['duplicate', 'missing_parent', 'missing_neighbor'].includes(a.reason)) {
      if (a.trial_tokens !== null) return false
    } else {
      if (a.trial_tokens === null || a.trial_tokens > cap_tokens) return false
      used = a.trial_tokens
    }
  }
  const blocks = evidence.map(({ id, text }) => ({ id, text }))
  return !linked.size && used === used_tokens && JSON.stringify({ blocks }) === context.serialized
}

const retiredMessage = 'This encoder is retired. Create a new collection and import your PDFs.'

export async function search(corpus: Bundle, request: Run['config'], signal: AbortSignal, reuse?: Run['rewrite']) {
  const parsed = result.safeParse(await json('/search', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
      ...request, reuse, expected_bundle_id: corpus.bundle_id,
    }),
  }, {
    ...vectorMessages,
    service_unavailable: 'Search is unavailable. Check the index and retry.',
    memory_limit: 'Free memory and retry the search.',
    index_unavailable: 'The search index could not be read. Verify and restart.',
    evidence_unavailable: 'Could not verify evidence. Check the index and rebuild.',
    retired_encoder: retiredMessage,
    stale_bundle: 'Collection changed. Refresh the catalog before searching.',
    input_too_long: 'The query exceeds the encoder token limit. Shorten it and retry.',
    pair_too_long: 'A query and passage exceed 512 tokens together. Shorten the query or disable reranking.',
    reranker_unavailable: 'Check the local MiniLM cross-encoder files or disable reranking.',
    unsupported_backend: 'Mode unavailable. Refresh the catalog and try again.',
    unknown_bundle: 'This corpus is unavailable. Reload to refresh the catalog.',
    invalid_reuse: 'Run the search again before requesting an answer.',
    invalid_request: 'Check the query, limits and component depth. Depth must be at least k.',
  }))
  if (!parsed.success || !matches(parsed.data, request, corpus) ||
      (reuse && JSON.stringify(reuse) !== JSON.stringify(parsed.data.rewrite))) {
    throw new Error('The search response did not match the request, source or context trace.')
  }
  return parsed.data
}

const member = z.object({
  document_id: digest, sha256: digest, source_kind: z.enum(['upload', 'arxiv']), reference: id,
  page_count: positive, size_bytes: positive, acquired_at: id, revision: id.nullable(),
  title: z.string().nullish(), warnings: z.array(id).optional(),
})
const collection = z.object({
  id, name: id, bundle_alias: id, read_only: z.boolean(), vector_error: vectorError,
  pending: z.object({ preset: id, model: id, chunk_profile: id }).nullish(),
  status: z.enum(['ready', 'empty', 'dirty', 'building', 'failed', 'unavailable', 'retired']),
  member_count: offset, passage_count: offset, active_digest: digest.nullable(), last_error: id.nullish(),
  chunking: z.object({
    profile: id, limit: positive, parent_limit: positive, overlap: offset.nullable(),
    boundary_model: id.nullable(), threshold: z.number().nullable(),
  }).optional(),
  preset: id, model: id.nullable(), chunk_profile: id.nullish(), modes: z.array(mode), dense_backends: z.array(backend),
}).refine(c => {
  if (c.status !== 'retired' && (c.status === 'ready') !== !!c.active_digest) return false
  if (c.bundle_alias === c.id) {
    return c.read_only && /^[\w-]+$/.test(c.id) && ['ready', 'unavailable'].includes(c.status)
  }
  return /^[a-f0-9]{32}$/.test(c.id) && c.bundle_alias === 'u_' + c.id &&
    c.status !== 'unavailable' && c.read_only === (c.status === 'retired')
})
const detail = z.object({ members: z.array(member) })
const inspection = z.object({
  bundle_id: digest.nullable(),
  inspection: z.object({
    document_id: digest, sha256: digest, warnings: z.array(id), extraction_id: digest,
    elements: z.array(z.object({
      element_id: digest, ordinal: offset, kind: id, text: z.string(), eligible: z.boolean(),
      page_range: z.tuple([positive, positive]), warnings: z.array(id),
    })),
  }),
  children: z.array(z.object({ passage_id: digest, ordinal: offset, spans: z.array(slice).min(1) })),
})
const summary = collection.and(z.object({ members: z.array(z.object({ id, title: id })).optional() }))
export type Collection = z.infer<typeof summary>
export type Member = z.infer<typeof member>
export type Inspection = z.infer<typeof inspection>

const libraryMessages = {
  retired_encoder: retiredMessage,
  stale_bundle: 'Collection changed. Refresh the library and check the build.',
  download_failed: 'Check the arXiv link and connection or import a local PDF.',
  intake_unavailable: 'Install the intake or ingestion group before importing.',
  assets_unavailable: 'Install the ingestion group and verify pinned Docling and tokenizer files.',
  memory_limit: 'Free memory or try a smaller PDF.',
  parser_timeout: 'Extraction timed out. Try a smaller PDF.',
  parser_failed: 'Extraction failed. Inspect the PDF and check Docling before retrying.',
  ...vectorMessages,
  source_changed: 'Verify the original PDF against a backup before retrying.',
  cleanup_failed: 'Check membership and retry library cleanup with the server stopped.',
  busy: 'The library is busy. Retry when the current operation finishes.',
  forbidden: 'Use the local application origin.',
  invalid_request: 'Check the collection settings or arXiv link.',
  invalid_document: 'Check the link or choose an unencrypted PDF with selectable text and up to 100 pages.',
  too_large: 'Choose a PDF up to 32 MiB or a shorter arXiv link.',
  invalid_type: 'Choose a PDF or enter an HTTPS arXiv link.',
  service_unavailable: 'Check local dependencies and source files, then retry.',
  not_found: 'This resource is no longer available. Refresh the library.',
}

function library(path: string, init: RequestInit) {
  return json('/collections' + path, { cache: 'no-store', ...init }, libraryMessages)
}

export async function listCollections(signal: AbortSignal) {
  return z.array(summary).parse(await library('', { signal }))
}

export async function members(c: Collection, signal: AbortSignal) {
  const body = await library('/' + c.id, { signal })
  const current = collection.parse(body)
  const docs = detail.parse(body).members
  if (current.id !== c.id || current.active_digest !== c.active_digest || current.status !== c.status ||
      docs.length !== c.member_count) throw new Error('Collection changed. Refresh the library.')
  return docs
}

export async function inspect(c: Collection, doc: Member, signal: AbortSignal) {
  const data = inspection.parse(await library('/' + c.id + '/documents/' + doc.document_id, { signal }))
  const info = data.inspection
  const elements = new Map(info.elements.map(e => [e.element_id, e]))
  if (info.document_id !== doc.document_id || info.sha256 !== doc.sha256 || data.bundle_id !== c.active_digest ||
      info.elements.some((e, i) => e.ordinal !== i) || data.children.some((child, i) =>
        child.ordinal !== i || child.spans.some(s => !elements.has(s.element_id)))) {
    throw new Error('The inspection does not match this document. Refresh the library.')
  }
  return data
}

export async function change(path: string, data?: File | Record<string, unknown>) {
  const init: RequestInit = data instanceof File
    ? { method: 'POST', body: data, headers: { 'Content-Type': 'application/pdf', 'X-Filename': encodeURIComponent(data.name) } }
    : data ? { method: 'POST', body: JSON.stringify(data), headers: { 'Content-Type': 'application/json' } }
      : { method: 'DELETE' }
  const body = await library(path, init)
  const status = z.object({ cleanup_pending: z.boolean().optional() }).parse(body)
  if (status.cleanup_pending) return { message: 'Cleanup pending. Stop the service and retry library cleanup in the CLI.' }
  if (path.endsWith('/documents')) {
    const imported = z.object({ member, duplicate: z.boolean() }).parse(body)
    return { message: imported.duplicate ? 'Already in this collection.' : 'Document imported. Build to search it.' }
  }
  if (!data) return { message: 'Removed from the library.' }
  const c = collection.parse(body)
  return { alias: c.bundle_alias, message: path ? 'Collection ready.' : 'Collection created. Import your first paper.' }
}
