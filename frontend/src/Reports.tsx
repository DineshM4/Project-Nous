import { useRef, useState } from 'react'
import { z } from 'zod'

const id = z.string().regex(/^\d{1,20}$/)
const hash = z.string().regex(/^[0-9a-f]{64}$/)
const score = z.number().min(0).max(1)
const row = z.strictObject({
  qid: id, positive: z.array(id).min(1), ranking: z.array(id).max(10),
  hits: z.array(z.int().min(1).max(10)), ndcg: score, recall: score,
}).refine(r => {
  const hits = r.ranking.flatMap((doc, i) => r.positive.includes(doc) ? [i + 1] : [])
  return new Set(r.ranking).size === r.ranking.length && new Set(r.positive).size === r.positive.length &&
    hits.join() === r.hits.join() && !!r.hits.length === !!r.ndcg && !!r.hits.length === !!r.recall
})
const report = z.strictObject({
  version: z.literal(1), dataset: z.literal('beir-scifact'), split: z.enum(['train', 'test']),
  historical: z.boolean(), bundle_id: hash, manifest_sha256: hash,
  mode: z.enum(['lexical', 'dense', 'hybrid']), rerank: z.boolean(), encoder: z.string().max(120).nullable(),
  pool: z.int().min(10).max(50),
  metrics: z.strictObject({
    queries: z.int(), positive_pairs: z.int(), failed: z.literal(0), empty: z.int(), underfilled: z.int(),
    'recall@10': score, 'ndcg@10': score, 'rr@10': score.optional(),
  }),
  latency: z.strictObject({ count: z.int(), p50_ms: z.number().nonnegative(), p95_ms: z.number().nonnegative() }),
  trace: z.array(row).max(300),
}).refine(({ trace, metrics: m, split, latency, historical }) =>
  trace.length === (split === 'train' ? 100 : 300) && new Set(trace.map(t => t.qid)).size === trace.length &&
  m.queries === trace.length && m.positive_pairs === trace.reduce((n, t) => n + t.positive.length, 0) &&
  m.empty === trace.filter(t => !t.ranking.length).length && m.underfilled === trace.filter(t => t.ranking.length < 10).length &&
  historical === (m['rr@10'] == null) && latency.count === 3 * trace.length && latency.p50_ms <= latency.p95_ms)
type Report = z.infer<typeof report>

async function read(file: File) {
  if (file.size > 512 * 1024) throw new Error()
  return report.parse(JSON.parse(await file.text()))
}

function Result({ data, index }: { data: Report; index: number }) {
  const { metrics, latency } = data
  const item = data.trace[index]
  return <article>
    <h3>{data.mode}{data.rerank && ' · reranked'}</h3>
    <p>{data.encoder ?? 'BM25'} · Pool {data.pool} · {metrics.underfilled} short lists</p>
    <p>Recall@10 {metrics['recall@10'].toFixed(4)} · nDCG@10 {metrics['ndcg@10'].toFixed(4)}
      {metrics['rr@10'] != null && ' · MRR@10 ' + metrics['rr@10'].toFixed(4)}</p>
    <p>Ranking p50 / p95 · {latency.p50_ms.toFixed(2)} / {latency.p95_ms.toFixed(2)} ms</p>
    <small>Build {data.bundle_id}</small>
    <small>Manifest {data.manifest_sha256}</small>
    <p><strong>{item.hits.length ? 'Relevant at ' + item.hits.map(i => '#' + i).join(', ') : 'No judged hit'}</strong>
      {' · nDCG ' + item.ndcg.toFixed(4)}</p>
    <ol>{item.ranking.map((doc, i) => <li key={doc}>
      {doc}{item.hits.includes(i + 1) && <strong> · judged relevant</strong>}
    </li>)}</ol>
  </article>
}

export function Reports() {
  const [data, setData] = useState<Report[]>([])
  const [index, select] = useState(0)
  const [error, fail] = useState(false)
  const sequence = useRef(0)

  async function load(files: File[]) {
    const current = ++sequence.current
    fail(false)
    setData([])
    if (!files.length) return
    try {
      if (files.length > 2) throw new Error()
      const reports = await Promise.all(files.map(read))
      const [a, b] = reports
      if (b && (a.split !== b.split || a.historical !== b.historical ||
          a.trace.some((t, i) => t.qid !== b.trace[i].qid || t.positive.join() !== b.trace[i].positive.join()))) throw new Error()
      if (current === sequence.current) {
        select(0)
        setData(reports)
      }
    } catch {
      if (current === sequence.current) fail(true)
    }
  }

  const [a, b] = data
  const deltas = b && b.trace.map((r, i) => r.ndcg - a.trace[i].ndcg)
  return <details className="reports">
    <summary>Compare saved SciFact reports</summary>
    <p>Select one or two JSON summaries from <code>python -m eval.check_ir RUN --summary FILE</code>.
      Files stay in this tab. Use the same split and release for a pair.</p>
    <input type="file" aria-label="SciFact summaries" multiple accept=".json" onChange={e => load(Array.from(e.target.files ?? []))} />
    {error && <p role="alert">Choose compatible, checked SciFact summaries up to 512 KiB each.</p>}
    {a && <>
      <h2>{a.historical ? 'Historical' : 'v3'} · {a.split === 'train' ? 'Development' : 'Inspected test'} · {a.trace.length} queries</h2>
      {deltas && <p>Second run by nDCG@10 · {deltas.filter(d => d > 0).length} wins · {
        deltas.filter(d => d === 0).length} ties · {deltas.filter(d => d < 0).length} losses</p>}
      <label>Trace query<select value={index} onChange={e => select(Number(e.target.value))}>
        {a.trace.map((t, i) => <option value={i} key={t.qid}>{t.qid}
          {deltas ? ' · Δ ' + deltas[i].toFixed(4) : t.hits.length ? '' : ' · miss'}</option>)}
      </select></label>
      <p>Judged documents · {a.trace[index].positive.join(', ')}</p>
      <div>{data.map((r, i) => <Result key={i} data={r} index={index} />)}</div>
    </>}
  </details>
}
