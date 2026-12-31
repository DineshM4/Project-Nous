import limits from '../limits.json'
import { z } from 'zod'

export const id = z.string().min(1)
export const digest = z.string().regex(/^[a-f0-9]{64}$/)
export const mode = z.enum(['lexical', 'dense', 'hybrid'])
export const backend = z.enum(['qdrant-exact', 'qdrant'])
export const positive = z.int().positive()
export const offset = z.int().nonnegative()
export const slice = z.object({ element_id: id, start: offset, end: positive }).refine(s => s.start < s.end)

export const vectorMessages = {
  encoder_unavailable: 'Verify the local encoder files and restart.',
  migration_required: 'Migrate this index to local Qdrant to enable semantic and hybrid search.',
  qdrant_unavailable: 'Local Qdrant is unavailable. Check the service and client.',
  collection_missing: 'The Qdrant collection is missing. Restore a verified backup or rebuild.',
  vector_stale: 'Qdrant verification failed. Check the build and restore or rebuild it.',
}
export const vectorError = z.enum(Object.keys(vectorMessages) as (keyof typeof vectorMessages)[]).nullish()
export const retiredMessage = 'This encoder is retired. Create a new collection and import your PDFs.'

export function candidatePool(k: number, rerank: boolean) {
  return rerank ? Math.max(limits.rerankPool, k) : k
}
