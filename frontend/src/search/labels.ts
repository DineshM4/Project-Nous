import type { Run } from '../api/search'

export type Decision = Run['context']['decisions'][number]
export function membership(d: Decision) {
  return d.evidence_id ? 'Selected' : d.decision === 'counter_unavailable' ? 'Unpacked' : 'Omitted'
}

export const engines = { 'qdrant-exact': 'Qdrant exact', qdrant: 'Qdrant approximate' }
export type Engine = keyof typeof engines
export const modeNames = { lexical: 'Lexical · BM25', dense: 'Dense · Cosine', hybrid: 'Hybrid RRF' }
