import limits from '../limits.json'
import { z } from 'zod'
import { ApiError, json } from './client'
import { backend, digest, id, mode, offset, positive, retiredMessage, slice, vectorError, vectorMessages } from './shared'
import { matches } from './validation'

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
  if (!result.success) throw new ApiError('The search catalog could not be read.')
  if (!result.data.length) throw new ApiError('No search indexes are ready. Waiting for an available collection.')
  return result.data
}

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
  component_depth: positive.max(limits.depth).nullable(), rrf_constant: positive.max(limits.rrf).nullable(),
  k: positive.max(limits.topK), context_tokens: z.int().min(limits.minContext).max(limits.maxContext),
  mmr_relevance: z.enum(['cosine', 'cross_encoder']),
  mmr_pool: positive.max(limits.rerankPool).nullable(),
  expansion: z.enum(['flat', 'neighbors', 'parent']), mmr_lambda: z.number().min(0).max(1).nullable(),
})
const branch = z.array(z.object({
  passage_id: id, rank: positive, score: z.number(), contribution: z.number().positive().nullable(),
})).max(limits.depth)
const answer = z.strictObject({
  status: z.enum(['supported', 'partial', 'insufficient', 'no_evidence', 'missing_key', 'unavailable',
    'timeout', 'quota', 'provider_error', 'limit', 'malformed', 'invalid_citation']),
  claims: z.array(z.strictObject({ text: z.string().trim().min(1).max(800), evidence_ids: z.array(digest).min(1).max(8) })).max(8),
  model: id, prompt_version: id, estimated_input_tokens: offset.nullable(),
  input_tokens: offset.nullable(), output_tokens: offset.nullable(),
})
const rewrite = z.strictObject({
  requested: z.boolean(), applied: z.boolean(), status: z.enum(['disabled', 'unchanged', 'applied', 'fallback']),
  effective_query: id.refine(q => q.trim() === q && Array.from(q).length <= limits.queryLength),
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
    device: id, batch_size: positive, max_wordpieces: positive, pool_size: positive.max(limits.topK),
    movements: z.array(z.object({
      passage_id: id, before_rank: positive, after_rank: positive, displacement: z.int(),
      retrieval_score: z.number(), score: z.number(),
    })).max(limits.topK),
  }).nullable(),
  qdrant: z.object({ collection: z.string().regex(/^nous_[a-f0-9]{64}_[a-f0-9]{64}$/), exact: z.boolean(), ef: positive.nullable() }).nullable(),
  branches: z.strictObject({ lexical: branch.optional(), dense: branch.optional() }),
  timings_ms: z.record(id, z.number().nonnegative()),
  query_truncated: z.boolean(),
  encoder: z.looseObject({ model: id, revision: id, snapshot_sha256: digest, max_wordpieces: positive }).nullable(),
  config, request_id: id, bundle_id: digest, dataset_id: id, results: z.array(hit).max(limits.topK),
  context: z.object({
    status: z.enum(['packed', 'counter_unavailable']), count_rule: z.literal('minilm-json-specials-v1'),
    counter_revision: id, counter_sha256: digest, cap_tokens: positive, used_tokens: positive.nullable(),
    serialized: id.nullable(), supplied_ids: z.array(id), decisions: z.array(decision), evidence: z.array(evidence),
  }),
  retrieval_ms: z.number().nonnegative(), packing_ms: z.number().nonnegative(),
})
export type Run = z.infer<typeof result>
export type Hit = z.infer<typeof hit>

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
    pair_too_long: 'A query and passage exceed ' + limits.pairTokens + ' tokens together. Shorten the query or disable reranking.',
    reranker_unavailable: 'Check the local MiniLM cross-encoder files or disable reranking.',
    unsupported_backend: 'Mode unavailable. Refresh the catalog and try again.',
    unknown_bundle: 'This corpus is unavailable. Reload to refresh the catalog.',
    invalid_reuse: 'Run the search again before requesting an answer.',
    invalid_request: 'Check the query, limits, component depth and MMR settings.',
  }))
  if (!parsed.success || !matches(parsed.data, request, corpus) ||
      (reuse && JSON.stringify(reuse) !== JSON.stringify(parsed.data.rewrite))) {
    throw new ApiError('The search response did not match the request, source or context trace.')
  }
  return parsed.data
}
