import { useRef, useState } from 'react'
import { z } from 'zod'

const hash = z.string().regex(/^[0-9a-f]{64}$/)
const fraction = z.number().min(0).max(1)
const stage = z.strictObject({
  groups: z.array(z.boolean()), group_recall: fraction.nullable(), complete: z.boolean().nullable(),
  character_coverage: fraction.nullable(), unique_chars: z.int().nonnegative(),
  repeated_fraction: fraction.nullable(), distinct_location_copies: z.int().nonnegative(),
}).refine(s => {
  const n = s.groups.length
  return s.group_recall === (n ? s.groups.filter(Boolean).length / n : null) &&
    s.complete === (n ? s.groups.every(Boolean) : null) && (s.character_coverage === null) === !n &&
    (s.repeated_fraction === null) === !s.unique_chars && (!s.complete || s.character_coverage === 1)
})
const depths = z.array(z.int().min(1).max(20).nullable())
const trace = z.strictObject({
  branches: z.strictObject({lexical: depths.optional(), dense: depths.optional(), final: depths}),
  packing_order: z.array(z.int().min(1).max(5)).max(5),
  indexed: z.array(z.boolean()), before: stage, after: stage, tokens: z.int().min(10).max(2048), additions: z.int().nonnegative(),
  decisions: z.array(z.enum(['supplied', 'overlap', 'over_budget', 'duplicate'])).max(5),
  relevant_ranks: z.array(z.int().positive()).max(5),
}).refine(t => t.before.groups.length === t.after.groups.length && t.indexed.length === t.before.groups.length &&
  Object.values(t.branches).every(group => group?.length === t.indexed.length) &&
  t.branches.final.every((rank, i) => (rank !== null) === t.before.groups[i] && (!rank || rank <= t.decisions.length)) &&
  t.packing_order.length === t.decisions.length && new Set(t.packing_order).size === t.decisions.length &&
  t.packing_order.every(rank => rank <= t.decisions.length) &&
  t.indexed.every((ok, i) => ok || (!t.before.groups[i] && !t.after.groups[i])) &&
  (t.before.groups.length || !t.relevant_ranks.length) &&
  t.relevant_ranks.every((r, i) => r <= t.decisions.length && (!i || t.relevant_ranks[i - 1] < r)))
const allowed = ['structure-minilm', 'structure-bge-m3', 'fixed-minilm', 'sliding-minilm', 'semantic-minilm']
  .flatMap(build => ['hybrid/flat', 'hybrid/neighbors', 'hybrid/parent',
    ...(build.startsWith('structure-') ? ['dense/flat'] : []),
    ...(build === 'structure-minilm' ? ['lexical/flat', 'mmr/flat', 'rerank/flat'] : []),
  ].map(method => build + '/' + method))
const variant = z.strictObject({
  name: z.enum(allowed),
  bundle_id: hash, trace: z.array(trace).max(12),
  latency: z.strictObject({count: z.int(), p50_ms: z.number().nonnegative(), p95_ms: z.number().nonnegative()}),
  documents: z.strictObject({'recall@5': fraction, 'ndcg@5': fraction, 'rr@5': fraction}),
})
const original = z.strictObject({
  version: z.literal(1), dataset: z.literal('papers'), split: z.enum(['development', 'reserved']),
  provisional: z.boolean(), manifest_sha256: hash, labels_sha256: hash, papers: z.union([z.literal(2), z.literal(6)]),
  k: z.literal(5), cap: z.literal(1024), losses: z.array(z.int().nonnegative()).max(12),
  variants: z.array(variant).length(allowed.length),
})
const nativeBuilds = ['mini-structure-224/minilm', 'mini-structure-224/bge-m3', 'bge-structure-512/bge-m3',
  'bge-structure-256/bge-m3', 'bge-structure-768/bge-m3', 'bge-fixed-512/bge-m3', 'bge-sliding-512/bge-m3',
  'bge-semantic-512-t55/bge-m3', 'bge-semantic-512-t70/bge-m3']
const nativeNames = (build: string) => ['dense/flat', 'hybrid/flat', 'hybrid/neighbors', 'hybrid/parent']
  .flatMap(method => [1024, 2048].map(cap => [build, method, cap].join('/')))
const native = original.omit({cap: true}).extend({
  version: z.literal(2), provisional: z.literal(false), papers: z.literal(6),
  variants: z.array(variant.extend({name: z.enum(nativeBuilds.flatMap(nativeNames))})).min(24).max(72),
}).refine(({variants, split}) => {
  const byName = new Map(variants.map(v => [v.name, v]))
  const builds = nativeBuilds.filter((build, i) => i < 3 || variants.some(v => v.name.startsWith(build + '/')))
  return (split === 'development' ? builds.length === nativeBuilds.length : builds.length <= 4) &&
    builds.every(build => nativeNames(build).every(n => byName.has(n)) &&
      new Set(nativeNames(build).map(n => byName.get(n)?.bundle_id)).size === 1)
})
const report = z.discriminatedUnion('version', [original, native]).refine(({version, variants, losses, provisional, split, papers}) => {
  const n = provisional ? 4 : 12
  if (!variants.length) return false
  const groups = variants[0].trace.map(r => r.before.groups.length)
  return (provisional ? split === 'development' : papers === 6) && losses.length === n &&
    groups.filter(g => !g).length === (provisional ? 0 : 3) &&
    new Set(variants.map(v => v.name)).size === variants.length &&
    variants.every(v => v.trace.length === n && v.latency.count === 3 * n && v.latency.p50_ms <= v.latency.p95_ms &&
      v.trace.every((r, i) => r.before.groups.length === groups[i] &&
        r.tokens <= (version === 2 && v.name.endsWith('/2048') ? 2048 : 1024)))
})
type Stage = z.infer<typeof stage>
const pct = (n: number | null) => n === null ? 'n/a' : (100 * n).toFixed(1) + '%'
const average = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

function Coverage({ title, data }: {title: string; data: Stage}) {
  return <p><strong>{title}</strong> · {data.groups.length ?
    data.groups.map((v, i) => 'Group ' + (i + 1) + (v ? ' covered' : ' missed')).join(', ') : 'Control'}
    <br />Character coverage {pct(data.character_coverage)} · Repeated {pct(data.repeated_fraction)}
    {' · '}{data.distinct_location_copies} copies at other locations</p>
}

function Comparison({ data }: { data: z.infer<typeof report> }) {
  const { variants, provisional, split, papers, losses } = data
  const [pair, setPair] = useState(data.version === 2 ?
    ['mini-structure-224/minilm/hybrid/flat/1024', 'mini-structure-224/bge-m3/hybrid/flat/1024'] :
    ['structure-minilm/hybrid/flat',
    provisional ? 'structure-minilm/hybrid/neighbors' : 'structure-bge-m3/hybrid/flat'])
  const [query, select] = useState(0)
  const [a, b] = pair.map(name => variants.find(v => v.name === name)!)
  const parts = pair.map(name => (data.version === 2 ? name : name.replace('-', '/')).split('/'))
  const changed = ['chunking', 'encoder', 'ranking or selection', 'expansion', 'evidence budget'].filter((_, i) => parts[0][i] !== parts[1][i])
  const pipeline = parts[0][1] !== parts[1][1] && parts.every(([chunks, model]) =>
    chunks.startsWith(model === 'minilm' ? 'mini-' : 'bge-'))
  const deltas = a.trace.map((row, i) => row.after.group_recall === null ? null :
    b.trace[i].after.group_recall! - row.after.group_recall)
  const judged = deltas.filter(d => d !== null)
  const wins = judged.filter(d => d > 0).length
  return <>
    <h2>{provisional ? 'Provisional pilot' : 'Reviewed'} · {split} · {papers} papers</h2>
    <p>Top {data.k} children · {data.version === 1 ? '1024 tokens' : 'Shared MiniLM evidence counter'} · {judged.length} answerable · {deltas.length - judged.length} controls</p>
    {split === 'reserved' && <p>Previously inspected questions. This split is no longer unseen.</p>}
    <p>Changed settings · {changed.join(', ')}
      {pipeline ? ' · Model-native pipelines' : changed.length === 1 && changed[0] === 'encoder' ? ' · Encoder only' : ''}
    </p>
    <p>Second variant by packed group recall · {wins} {wins === 1 ? 'win' : 'wins'} · {
      judged.filter(d => d === 0).length} ties · {judged.filter(d => d < 0).length} losses</p>
    <label>Paper question<select value={query} onChange={e => select(Number(e.target.value))}>
      {deltas.map((d, i) => <option key={i} value={i}>{provisional ? 'pilot-' : 'Question '}{i + 1}
        {d === null ? ' · control' : ' · Δ ' + pct(d)}{losses[i] ? ' · extraction loss' : ''}</option>)}
    </select></label>
    <div>{[a, b].map((v, side) => {
      const row = v.trace[query]
      const positive = v.trace.filter(t => t.before.groups.length)
      return <article key={side}>
        <label>{side ? 'Second variant' : 'First variant'}
          <select value={v.name} onChange={e => setPair(pair.map((name, i) => i === side ? e.target.value : name))}>
            {variants.map(x => <option key={x.name} disabled={x.name === pair[1 - side]}>{x.name}</option>)}
          </select>
        </label>
        <h3>Across answerable questions</h3>
        <p>Group recall before {pct(average(positive.map(t => t.before.group_recall!)))} · packed {
          pct(average(positive.map(t => t.after.group_recall!)))} · complete {positive.filter(t => t.after.complete).length}/{positive.length}</p>
        <p>Document recall@5 {pct(v.documents['recall@5'])} · nDCG@5 {v.documents['ndcg@5'].toFixed(3)}
          {' · '}MRR@5 {v.documents['rr@5'].toFixed(3)}</p>
        <p>All queries, rank and pack p50 / p95 · {v.latency.p50_ms.toFixed(1)} / {v.latency.p95_ms.toFixed(1)} ms</p>
        <h3>Selected question</h3>
        {row.before.groups.length ? <p>Judged paper at ranks · {row.relevant_ranks.join(', ') || 'none'}</p>
          : <p>Insufficient evidence control. Excluded from relevance and coverage averages.</p>}
        {row.indexed.includes(false) && <p>Missing from the index · {row.indexed.flatMap((ok, i) => ok ? [] : [i + 1]).join(', ')}</p>}
        {row.indexed.length > 0 && <p>First rank covering each group
          {Object.entries(row.branches).map(([branch, ranks]) => <span key={branch}>
            <br />{branch === 'lexical' ? 'BM25' : branch === 'dense' ? 'Dense' : 'Final'} · {ranks.map(r => r ? '#' + r : 'miss').join(', ')}
          </span>)}
        </p>}
        <Coverage title="Before packing" data={row.before} />
        <Coverage title="Packed" data={row.after} />
        <p>{row.tokens} tokens · {row.additions} added source ranges</p>
        <p>Packing order · {row.packing_order.join(', ') || 'no candidates'}</p>
        <p>Decisions in retrieval order</p>
        <ol>{row.decisions.map((d, i) => <li key={i}>{d.replace('_', ' ')}</li>)}</ol>
        <small>Build {v.bundle_id}</small>
      </article>
    })}</div>
    <small>Manifest {data.manifest_sha256}</small>
    <small>Labels {data.labels_sha256}</small>
  </>
}

export function PaperReports() {
  const [data, show] = useState<z.infer<typeof report>>()
  const [error, fail] = useState(false)
  const seq = useRef(0)
  async function load(file?: File) {
    const request = ++seq.current
    show(undefined)
    fail(false)
    if (!file) return
    try {
      if (file.size > 3 * 1024 * 1024) throw new Error()
      const parsed = report.parse(JSON.parse(await file.text()))
      if (parsed.version === 1 && file.size > 512 * 1024) throw new Error()
      if (request === seq.current) show(parsed)
    } catch {
      if (request === seq.current) fail(true)
    }
  }
  return <details className="paper-reports">
    <summary>Compare saved full-paper results</summary>
    <p>Read-only archive for Phase 7 and 7B summaries. BGE-M3 is retired. The file stays in this tab. Historical source revisions are <code>5bc0b48</code> (Phase 7) and <code>927c58b</code> (Phase 7B).</p>
    <input type="file" aria-label="Full-paper summary" accept=".json" onChange={e => load(e.target.files?.[0])} />
    {error && <p role="alert">Choose a checked full-paper summary up to 512 KiB, or a native comparison up to 3 MiB.</p>}
    {data && <Comparison data={data} />}
  </details>
}
