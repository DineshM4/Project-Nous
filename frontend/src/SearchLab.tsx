import { useEffect, useRef, useState, type FormEvent } from 'react'
import { loadCatalog, search, type Bundle, type Hit, type Run } from './searchApi'

const names: Record<string, string> = {
  'nous-fixture': 'Synthetic papers', 'nous-approved-papers': 'Approved papers', 'beir-scifact': 'BEIR SciFact',
}

function Source({ hit }: { hit: Hit }) {
  const loc = hit.locator
  const credit = hit.attribution
  return <>
    {loc.kind === 'pdf_page' &&
      <a className="source" target="_blank" rel="noreferrer"
        href={loc.source_link.startsWith('tests/') ? '/' + loc.source_link : loc.source_link}>
        Open PDF at page {loc.value} ↗<span className="sr-only"> (new tab)</span>
      </a>}
    <details className="source-info">
      <summary>{loc.kind === 'pdf_page' ? 'Source details' : 'Open record ' + loc.record_id}</summary>
      <blockquote>{hit.text}</blockquote>
      {loc.kind === 'pdf_page'
        ? <p>Revision {loc.revision} · Page {loc.value} · {loc.source_spans.map(s =>
          'Block ' + s.native_block + ' [' + s.start + ', ' + s.end + ')').join(' · ')}</p>
        : <>
          <p>Record {loc.record_id} · Release {loc.release}</p>
          {loc.fields && Object.entries(loc.fields).map(([key, [start, end]]) =>
            <span key={key}>{key} [{start}, {end}) </span>)}
        </>}
      <p>{typeof credit === 'string' ? credit : [credit.authors.join(' · '), credit.copyright_notice,
        credit.change_notice].filter(Boolean).join(' ')}</p>
      <p>{typeof hit.license === 'string' ? hit.license :
        Object.entries(hit.license).filter(([, v]) => v).map(([key, v]) =>
          key.replaceAll('_', ' ') + ' ' + v).join(' · ')}</p>
      <p>{hit.reuse}</p>
      <small>Content SHA-256 {hit.content_sha256}</small>
    </details>
  </>
}

type Decision = Run['context']['decisions'][number]
function membership(d: Decision) {
  return d.decision === 'supplied' ? 'Selected' : 'Omitted'
}

const engines = { numpy: 'NumPy exact', 'qdrant-exact': 'Qdrant exact', qdrant: 'Qdrant' }
type Engine = keyof typeof engines
const modeNames = { lexical: 'Lexical', dense: 'Dense', hybrid: 'Hybrid RRF' }

function Passage({ hit, trace, previous, comparing, branches }: {
  branches: Run['branches']
  hit: Hit; trace: Decision; previous?: Decision; comparing: boolean
}) {
  const title = typeof hit.attribution === 'string' ? hit.title : hit.attribution.title
  const selected = trace.decision === 'supplied'
  return <li className="hit" data-passage-id={hit.passage_id}>
    <div className="hit-head">
      <strong>#{hit.rank}</strong>
      <code>Score {hit.score}</code>
      <span className={selected ? 'selected' : 'omitted'}>{membership(trace)}</span>
    </div>
    {branches.dense && <div className="components">
      {Object.entries(branches).map(([name, list]) => {
        const row = list.find(candidate => candidate.passage_id === hit.passage_id)
        return <small key={name}>{name === 'dense' ? 'Cosine' : 'BM25'} {row
          ? '#' + row.rank + ' · ' + row.score + (row.contribution ? ' · RRF +' + row.contribution.toFixed(6) : '')
          : 'outside candidate list · RRF +0'}</small>
      })}
    </div>}
    {comparing && <p className="delta">{previous
      ? (previous.rank === hit.rank ? 'Rank unchanged' : 'Rank ' + previous.rank + ' → ' + hit.rank)
        + ' · ' + (membership(previous) === membership(trace) ? 'Selection unchanged' :
          membership(previous) + ' → ' + membership(trace))
      : 'New in ranking'}</p>}
    <h3>{title ?? hit.document_id}</h3>
    <small>{hit.document_id} · Passage {hit.passage_id}</small>
    <p className="excerpt">{hit.locator.kind === 'dataset_record' && hit.title
      ? hit.text.slice(hit.title.length).trimStart() : hit.text}</p>
    <p className="reason">{trace.decision === 'duplicate' ? 'Duplicate passage' :
      selected ? 'Fits the budget' : 'Over budget'} · {trace.bytes_before} bytes before
      {trace.trial_bytes !== null && ' · ' + trace.trial_bytes + ' bytes if added'}
      {trace.span && ' · Span [' + trace.span.join(', ') + ')'}</p>
    <Source hit={hit} />
  </li>
}

function saveRun(run: Run) {
  const link = document.createElement('a')
  link.download = 'nous-' + run.request_id + '.json'
  link.href = URL.createObjectURL(new Blob([JSON.stringify(run)], { type: 'application/json' }))
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function Summary({ run }: { run: Run }) {
  const c = run.config
  return <>
    <p className="run-query">“{c.query}”</p>
    <p className="run-meta">{modeNames[c.mode]}{c.dense_backend && ' · ' + engines[c.dense_backend]}
      {c.mode === 'hybrid' && ' · depth ' + c.component_depth + ' · constant ' + c.rrf_constant}
      {' · '}{names[run.dataset_id] ?? run.dataset_id} · {c.document_ids?.[0] ?? 'All documents'}
      {' · k = '}{c.k} · {run.results.length} ranked · {run.context.supplied_ids.length} selected</p>
    {run.query_truncated && <p className="notice">MiniLM truncated the query at {run.encoder?.max_wordpieces} wordpieces.</p>}
    <div className="usage">
      <progress aria-label="Context bytes used" max={c.context_bytes} value={run.context.used_bytes} />
      <strong>{run.context.used_bytes} / {c.context_bytes} bytes</strong>
    </div>
    <details>
      <summary>Run details</summary>
      <p>Retrieval {run.retrieval_ms.toFixed(2)} ms · Packing {run.packing_ms.toFixed(2)} ms</p>
      <p>{Object.entries(run.timings_ms).map(([stage, ms]) => stage + ' ' + ms.toFixed(2) + ' ms').join(' · ')}</p>
      {run.encoder && <small>{run.encoder.model} · {run.encoder.revision}</small>}
      {run.qdrant && <small>Collection {run.qdrant.collection} · {run.qdrant.exact ? 'Exact' : 'ef ' + run.qdrant.ef}</small>}
      <p>UTF-8 bytes include the JSON envelope. Generation and citation validation did not run.</p>
      <small>Request {run.request_id}</small>
      <small>Dataset {run.dataset_id} · {c.bundle_id}</small>
      <small>Bundle {run.bundle_id}</small>
      <button className="claim" onClick={() => saveRun(run)}>Save run JSON</button>
    </details>
  </>
}

function Ranking({ run, previous }: { run: Run; previous?: Run }) {
  const old = new Map(previous?.context.decisions.map(d => [d.passage_id, d]))
  const ids = new Set(run.results.map(h => h.passage_id))
  const dropped = previous?.context.decisions.filter(d => !ids.has(d.passage_id)) ?? []
  return <>
    {previous && <details className="previous">
      <summary>Previous run · {previous.context.cap_bytes} bytes · {previous.context.supplied_ids.length} selected</summary>
      <Summary run={previous} />
      <ol>{previous.results.map((h, i) =>
        <li key={i}>{membership(previous.context.decisions[i])} · {h.document_id}<small>{h.passage_id}</small></li>)}</ol>
    </details>}
    <Summary run={run} />
    {dropped.length > 0 && <details className="dropped">
      <summary>{dropped.length} left the ranking</summary>
      {dropped.map(d => <small key={d.rank}>Previously #{d.rank} · {membership(d)} · {d.passage_id}</small>)}
    </details>}
    {!run.results.length ? <p className="notice">No matching passages. Try different terms or a wider scope.</p> :
      !run.context.supplied_ids.length && <p className="notice">No passages selected. Increase the byte budget to fit a passage.</p>}
    <ol className="hits">{run.results.map((hit, i) =>
      <Passage key={hit.rank} branches={run.branches} hit={hit} trace={run.context.decisions[i]}
        previous={old.get(hit.passage_id)} comparing={!!previous} />)}</ol>
  </>
}

function Inspector({ catalog }: { catalog: Bundle[] }) {
  const pdf = catalog.filter(b => b.papers.length)
  const [explore, setExplore] = useState(false)
  const [corpus, setCorpus] = useState(catalog[0])
  const [mode, setMode] = useState<Run['config']['mode']>('lexical')
  const [paper, setPaper] = useState('')
  const [runs, setRuns] = useState<Run[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  useEffect(() => () => current.current?.abort(), [])

  function resetRequest() {
    current.current?.abort()
    setPending(false)
    setError('')
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    resetRequest()
    const form = new FormData(event.currentTarget)
    const query = String(form.get('query')).trim()
    if (!query || Array.from(query).length > 1024) {
      setError('Enter a query of 1 to 1,024 characters.')
      return
    }
    const request = new AbortController()
    current.current = request
    setPending(true)
    try {
      const run = await search(corpus, {
        bundle_id: corpus.alias, query, mode,
        dense_backend: mode === 'lexical' ? null : form.get('engine') as Engine,
        component_depth: mode === 'hybrid' ? Number(form.get('depth')) : null,
        rrf_constant: mode === 'hybrid' ? Number(form.get('constant')) : null, document_ids: paper ? [paper] : null,
        k: Number(form.get('k')), context_bytes: Number(form.get('budget')),
      }, request.signal)
      if (!request.signal.aborted) setRuns(last => [run, ...last.slice(0, 1)])
    } catch (err) {
      if (!request.signal.aborted) setError(err instanceof TypeError || !(err instanceof Error)
        ? 'Search is unavailable. Check the local service and retry.' : err.message)
    } finally {
      if (!request.signal.aborted) setPending(false)
    }
  }

  return <div className="workspace">
    <form className="library" onSubmit={submit} onChange={resetRequest}>
      <h2>Search settings</h2>
      {pdf.length > 0 && <div className="presets" role="group" aria-label="Preset">
        <button type="button" aria-pressed={!explore} onClick={() => {
          resetRequest(); setExplore(false); setPaper('')
        }}>Corpus search</button>
        <button type="button" aria-pressed={explore} onClick={() => {
          resetRequest(); setExplore(true)
          if (!corpus.papers.length) {
            setCorpus(pdf[0])
            setMode('lexical')
          }
        }}>Research Explorer</button>
      </div>}
      <label>Query<input type="search" name="query" required placeholder="Try inference time" /></label>
      <label>Corpus<select value={corpus.alias} onChange={e => {
        setMode('lexical')
        setCorpus(catalog.find(b => b.alias === e.target.value)!)
        setPaper('')
      }}>
        {(explore ? pdf : catalog).map(b =>
          <option key={b.alias} value={b.alias}>
            {names[b.dataset_id] ?? b.alias}{b.modes.includes('dense') ? ' + MiniLM' :
              b.alias.endsWith('-dense') ? ' (' + b.alias + ', lexical only)' : ''}
          </option>)}
      </select></label>
      {explore && <label>Paper<select value={paper} onChange={e => setPaper(e.target.value)}>
        <option value="">All papers</option>
        {corpus.papers.map(p => <option key={p.id} value={p.id}>{p.title} · {p.id}</option>)}
      </select></label>}
      {corpus.modes.length > 1 && <label>Mode<select value={mode} onChange={e =>
        setMode(e.target.value as Run['config']['mode'])}>
        {corpus.modes.map(m => <option key={m} value={m}>{modeNames[m]}</option>)}
      </select></label>}
      {mode !== 'lexical' && <label>Dense backend<select name="engine" defaultValue="numpy">
        {corpus.dense_backends.map(b => <option value={b} key={b}>{engines[b]}</option>)}
      </select></label>}
      {mode === 'hybrid' && <div className="limits">
        <label>Depth<input name="depth" type="number" min="1" max="100" required defaultValue="20" /></label>
        <label>RRF constant<input name="constant" type="number" min="1" max="1000" required defaultValue="60" /></label>
      </div>}
      <div className="limits" key="limits">
        <label>Top k<input name="k" type="number" min="1" max="50" required defaultValue="5" /></label>
        <label>Byte budget<input name="budget" type="number" min="13" max="32768" required defaultValue="3200" /></label>
      </div>
      <button className="compare" type="submit">{runs.length ? 'Run again' : 'Run search'} <span aria-hidden="true">→</span></button>
      <p className="hint">{{ lexical: 'Search matches any query term.', dense: 'MiniLM ranks passages by cosine similarity.',
        hybrid: 'RRF combines lexical and dense ranks. Set each list’s depth to at least k.' }[mode]} The budget limits which whole passages enter the context.</p>
    </form>
    <section className="results" aria-labelledby="ranked">
      <h2 id="ranked">Ranked passages</h2>
      {error && <div className="error" role="alert">{error}{runs.length > 0 && ' Showing the last successful run.'}</div>}
      <div role="status">{pending ? 'Searching…' : runs.length ?
        <span className="sr-only">{runs[0].results.length} ranked, {runs[0].context.supplied_ids.length} selected</span> :
        <p className="hint">Run a search to inspect scores, source locations and context decisions.</p>}</div>
      {runs.length > 0 && <Ranking key={runs[0].request_id} run={runs[0]} previous={runs[1]} />}
    </section>
  </div>
}

export function SearchLab() {
  const [catalog, setCatalog] = useState<Bundle[]>([])
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  useEffect(() => {
    const request = new AbortController()
    loadCatalog(request.signal).then(items => {
      if (!request.signal.aborted) setCatalog(items)
    }).catch(err => {
      if (!request.signal.aborted) setError(err instanceof TypeError ? 'Check the local service.' : err.message)
    })
    return () => request.abort()
  }, [attempt])

  return <main className="lab">
    <h1>Retrieval Lab</h1>
    <p className="intro">Trace a search from ranked passages to the context that fits your budget.</p>
    {error ? <div className="error" role="alert">Search unavailable. {error} <button onClick={() => {
      setError(''); setAttempt(n => n + 1)
    }}>Retry</button></div> : catalog.length ? <Inspector catalog={catalog} /> : <p role="status">Loading corpora…</p>}
  </main>
}
