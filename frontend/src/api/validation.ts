import type { z } from 'zod'
import fixture from '../../../tests/fixtures/search/manifest.json'
import type { Bundle, Hit, Run } from './search'
import { candidatePool, digest, type slice } from './shared'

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
  const pool = candidatePool(c.k, c.rerank)
  if (c.mmr_relevance === 'cross_encoder' && c.mmr_pool === null) return false
  if (c.mmr_pool !== null && (!hybrid || !c.rerank || c.mmr_lambda === null ||
      c.mmr_pool <= c.k || c.mmr_pool > pool)) return false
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
  if (!movements.every((m, i) => {
    const prev = movements[i - 1]
    return candidates.delete(m.passage_id) && m.after_rank === i + 1 && m.before_rank <= movements.length &&
      m.displacement === m.before_rank - m.after_rank &&
      (!prev || prev.score > m.score || (prev.score === m.score && prev.before_rank < m.before_rank))
  })) return false
  const eligible = new Map(movements.slice(0, c.mmr_pool ?? c.k).map(m => [m.passage_id, m.score]))
  return run.results.every((hit, i) => {
    const expected = c.mmr_pool === null ? movements[i]?.passage_id : run.mmr?.[i]
    return hit.passage_id === expected && eligible.get(hit.passage_id) === hit.score
  })
}

export function matches(run: Run, request: Run['config'], corpus: Bundle) {
  const { config } = run
  // The request selects an alias. The response must also match the catalog's snapshot digest.
  if (config.expected_bundle_id !== corpus.bundle_id || config.bundle_alias !== request.bundle_alias || config.bundle_alias !== corpus.bundle_alias ||
      run.bundle_id !== corpus.bundle_id ||
      run.dataset_id !== corpus.dataset_id || !corpus.modes.includes(config.mode)) return false
  if (config.query !== request.query || config.k !== request.k || config.context_tokens !== request.context_tokens ||
      config.expansion !== request.expansion || config.mmr_lambda !== request.mmr_lambda ||
      config.mmr_pool !== request.mmr_pool || config.mmr_relevance !== request.mmr_relevance ||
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
