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
      const Failure = code === 'stale_bundle' ? StaleBundle : Error
      throw new Failure((messages[code] ?? 'The request failed.') + ' Request ID: ' + request_id)
    }
    throw new Error('The service returned HTTP ' + response.status + '. Try again.')
  }
  return body
}

const id = z.string().min(1)
const digest = z.string().regex(/^[a-f0-9]{64}$/)
const mode = z.enum(['lexical', 'dense', 'hybrid'])
const backend = z.enum(['numpy', 'qdrant-exact', 'qdrant'])
const bundle = z.object({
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
  spans: z.array(slice).min(1), match_ids: z.array(id).min(1), context_only: z.array(slice),
})
const config = z.object({
  bundle_alias: id, expected_bundle_id: digest.nullish(), query: id, document_ids: z.array(id).nullable(), mode,
  dense_backend: backend.nullable(), rerank: z.boolean(),
  component_depth: positive.max(100).nullable(), rrf_constant: positive.max(1000).nullable(),
  k: positive.max(50), context_tokens: z.int().min(10).max(32768),
  expansion: z.enum(['flat', 'neighbors', 'parent']), mmr_lambda: z.number().min(0).max(1).nullable(),
})
const branch = z.array(z.object({
  passage_id: id, rank: positive, score: z.number(), contribution: z.number().positive().nullable(),
})).max(100)
const result = z.object({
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
  if ((config.expected_bundle_id != null && config.expected_bundle_id !== corpus.bundle_id) || config.bundle_alias !== request.bundle_alias || config.bundle_alias !== corpus.bundle_alias ||
      run.bundle_id !== corpus.bundle_id ||
      run.dataset_id !== corpus.dataset_id || !corpus.modes.includes(config.mode)) return false
  if (config.query !== request.query || config.k !== request.k || config.context_tokens !== request.context_tokens ||
      config.expansion !== request.expansion || config.mmr_lambda !== request.mmr_lambda ||
      JSON.stringify(config.document_ids) !== JSON.stringify(request.document_ids)) return false
  if (config.dense_backend && !corpus.dense_backends.includes(config.dense_backend)) return false
  if (config.mode !== request.mode || config.dense_backend !== request.dense_backend || config.rerank !== request.rerank ||
      config.rrf_constant !== request.rrf_constant || config.component_depth !== request.component_depth) return false
  return validBranches(run) && validContext(run, corpus)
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
    for (const key of e.match_ids) {
      const d = steps.get(key)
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

export async function search(corpus: Bundle, request: Run['config'], signal: AbortSignal) {
  const parsed = result.safeParse(await json('/search', {
    method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
      ...request, expected_bundle_id: corpus.bundle_id,
    }),
  }, {
    service_unavailable: request.dense_backend?.startsWith('qdrant')
      ? 'Qdrant search is unavailable. Select NumPy or verify the collection.'
      : 'Search is unavailable. Check the index and retry.',
    stale_bundle: 'Collection changed. Refresh the catalog before searching.',
    input_too_long: 'The query exceeds the encoder token limit. Shorten it and retry.',
    pair_too_long: 'A query and passage exceed 512 tokens together. Shorten the query or disable reranking.',
    reranker_unavailable: 'Check the local MiniLM cross-encoder files or disable reranking.',
    unsupported_backend: 'Mode unavailable. Refresh the catalog and try again.',
    unknown_bundle: 'This corpus is unavailable. Reload to refresh the catalog.',
    invalid_request: 'Check the query, limits and component depth. Depth must be at least k.',
  }))
  if (!parsed.success || !matches(parsed.data, request, corpus)) {
    throw new Error('The search response did not match the request, source or context trace.')
  }
  return parsed.data
}
