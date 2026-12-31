import type { Run } from '../api/search'

export type Decision = Run['context']['decisions'][number]
export function membership(d: Decision) {
  return d.evidence_id ? 'Selected' : d.decision === 'counter_unavailable' ? 'Unpacked' : 'Omitted'
}

export const engines = { 'qdrant-exact': 'Qdrant exact', qdrant: 'Qdrant approximate' }
export type Engine = keyof typeof engines
export const mmrLabel = 'Relevance vs. diversity (MMR)'
export const modeNames = {
  lexical: 'Keyword search (BM25)',
  dense: 'Semantic search (Cosine)',
  hybrid: 'Hybrid search (RRF)',
}
export const modeHelp = {
  lexical: 'Find passages that use your search terms, giving more weight to rare words.',
  dense: 'Find passages with a similar meaning even when the wording differs.',
  hybrid: 'Combine the keyword and semantic rankings into one list.',
}
