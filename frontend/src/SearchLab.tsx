import { useEffect, useRef, useState, type FormEvent } from 'react'
import { loadCatalog, search, StaleBundle, type Bundle, type Hit, type Run } from './searchApi'

const names: Record<string, string> = {
  'nous-fixture': 'Synthetic papers', 'nous-approved-papers': 'Approved papers', 'beir-scifact': 'BEIR SciFact',
}

function Source({ hit }: { hit: Hit }) {
  const loc = hit.locator
  const credit = hit.attribution
  if (loc.kind === 'pdf_slices') {
    const source = '/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source'
    const page = loc.spans[0].locations[0].page
    return <>
      <a className="source" target="_blank" rel="noreferrer" href={source + (page ? '#page=' + page : '')}>
        Open private PDF{page ? ' at page ' + page : ''} ↗
      </a>
      <details className="source-info"><summary>Source details</summary>
        <blockquote>{hit.text}</blockquote>
        <small>{hit.document_id} · Passage {hit.passage_id}</small>
        <p>Revision {loc.revision}</p>
        <small>Content SHA-256 {hit.content_sha256}</small>
        {loc.spans.map(s => <p key={s.element_id}>Element {s.element_id} [{s.start}, {s.end}) · {
          s.locations.map(l => l.page ? 'Page ' + l.page + ' (' + l.precision + ')' : 'Document').join(', ')
        }</p>)}
      </details>
    </>
  }
  return <>
    {loc.kind === 'pdf_page' &&
      <a className="source" target="_blank" rel="noreferrer"
        href={loc.source_link.startsWith('tests/') ? '/' + loc.source_link : loc.source_link}>
        Open PDF at page {loc.value} ↗<span className="sr-only"> (new tab)</span>
      </a>}
    <details className="source-info">
      <summary>{loc.kind === 'pdf_page' ? 'Source details' : 'Open record ' + loc.record_id}</summary>
      <blockquote>{hit.text}</blockquote>
      <small>{hit.document_id} · Passage {hit.passage_id}</small>
      {loc.element_range && <p>Element {loc.element_id} [{loc.element_range.join(', ')})</p>}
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
  return d.evidence_id ? 'Selected' : d.decision === 'counter_unavailable' ? 'Unpacked' : 'Omitted'
}

const engines = { numpy: 'NumPy exact', 'qdrant-exact': 'Qdrant exact', qdrant: 'Qdrant' }
type Engine = keyof typeof engines
const modeNames = { lexical: 'Lexical · BM25', dense: 'Dense · Cosine', hybrid: 'Hybrid RRF' }

function Passage({ hit, trace, previous, comparing, branches, before }: {
  branches: Run['branches']
  before?: number
  hit: Hit; trace: Decision; previous?: Decision; comparing: boolean
}) {
  const title = typeof hit.attribution === 'string' ? hit.title : hit.attribution.title
  const selected = !!trace.evidence_id
  return <li className="hit" data-passage-id={hit.passage_id}>
    <div className="hit-head">
      <strong>#{hit.rank}</strong>
      <code title={'Score ' + hit.score}>{before ? 'From #' + before + ' · Logit' : 'Score'} {Number(hit.score.toPrecision(6))}</code>
      <span className={selected ? 'selected' : 'omitted'}>{membership(trace)}</span>
    </div>
    {branches.lexical && branches.dense && <div className="components">
      {Object.entries(branches).map(([name, list]) => {
        const row = list.find(candidate => candidate.passage_id === hit.passage_id)
        return <small key={name}>{name === 'dense' ? 'Cosine' : 'BM25'} {row
          ? '#' + row.rank + ' · ' + Number(row.score.toPrecision(5)) + (row.contribution ? ' · RRF +' + row.contribution.toFixed(6) : '')
          : 'outside candidate list · RRF +0'}</small>
      })}
    </div>}
    {comparing && <p className="delta">{previous
      ? (previous.rank === hit.rank ? 'Rank unchanged' : 'Rank ' + previous.rank + ' → ' + hit.rank)
        + ' · ' + (membership(previous) === membership(trace) ? 'Selection unchanged' :
          membership(previous) + ' → ' + membership(trace))
      : 'New in ranking'}</p>}
    <h3>{title ?? hit.document_id}</h3>
    <p className="excerpt">{hit.locator.kind === 'dataset_record' && hit.title && hit.text.startsWith(hit.title + '\n')
      ? hit.text.slice(hit.title.length).trimStart() : hit.text}</p>
    {trace.attempts.map(a => <p className="reason" key={a.proposal}>
      {a.proposal} · {a.reason.replaceAll('_', ' ')}
      {a.tokens_before !== null && ' · ' + a.tokens_before + ' tokens before'}
      {a.trial_tokens !== null && ' · ' + a.trial_tokens + ' tokens if added'}
    </p>)}
    {trace.duplicate_of && <small>Same text as {trace.duplicate_of}</small>}
    {trace.evidence_id && <small>Evidence {trace.evidence_id}</small>}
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
      {run.reranker && ' · MiniLM reranked ' + run.reranker.movements.length + ' candidates'}
      {' · '}{names[run.dataset_id] ?? run.dataset_id} · {c.document_ids?.[0] ?? 'All documents'}
      {' · k = '}{c.k} · {run.results.length} ranked · {run.context.supplied_ids.length} selected</p>
    {run.context.used_tokens === null
      ? <p className="notice">Ranking only. Install the pinned MiniLM tokenizer to assemble evidence.</p>
      : <div className="usage">
        <progress aria-label="Context tokens used" max={c.context_tokens} value={run.context.used_tokens} />
        <strong>{run.context.used_tokens} / {c.context_tokens} tokens</strong>
      </div>}
    <details className="run-details">
      <summary>Run details</summary>
      <p>Retrieval {run.retrieval_ms.toFixed(2)} ms · Packing {run.packing_ms.toFixed(2)} ms</p>
      <p>{Object.entries(run.timings_ms).map(([stage, ms]) => stage + ' ' + ms.toFixed(2) + ' ms').join(' · ')}</p>
      {run.encoder && <small>{run.encoder.model} · {run.encoder.revision}</small>}
      {run.reranker && <>
        <small>{run.reranker.model} · {run.reranker.revision}</small>
        <p>Original rank → final rank · raw MiniLM logit</p>
        {run.reranker.movements.map(m => <small key={m.passage_id}>
          #{m.before_rank} → #{m.after_rank} · {m.score.toFixed(4)} · {m.passage_id}
        </small>)}
      </>}
      {run.qdrant && <small>Collection {run.qdrant.collection} · {run.qdrant.exact ? 'Exact' : 'ef ' + run.qdrant.ef}</small>}
      <p>Expansion · {c.expansion} · MiniLM counts the full JSON and special tokens.</p>
      <small>Counter revision {run.context.counter_revision}</small>
      {run.mmr && <p>MMR λ {c.mmr_lambda} · Packing order {run.mmr.map(id =>
        '#' + run.results.find(h => h.passage_id === id)!.rank).join(', ')}</p>}
      <p>Export includes your query and the full retrieved text.</p>
      <small>Request {run.request_id}</small>
      <small>Dataset {run.dataset_id} · {c.bundle_alias}</small>
      <small>Bundle {run.bundle_id}</small>
      <button className="save-run" onClick={() => saveRun(run)}>Save run JSON</button>
    </details>
  </>
}

function Ranking({ run, previous }: { run: Run; previous?: Run }) {
  const old = new Map(previous?.context.decisions.map(d => [d.passage_id, d]))
  const ids = new Set(run.results.map(h => h.passage_id))
  const dropped = previous?.context.decisions.filter(d => !ids.has(d.passage_id)) ?? []
  return <>
    <div className="results-title"><h2>Ranked passages</h2><span>{run.retrieval_ms.toFixed(2)} ms retrieval</span></div>
    {previous && <details className="previous">
      <summary>Previous run · {previous.context.cap_tokens} tokens · {previous.context.supplied_ids.length} selected</summary>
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
      run.context.used_tokens !== null && !run.context.supplied_ids.length && <p className="notice">No passages selected. Increase the token budget to fit a passage.</p>}
    {run.context.evidence.length > 0 && <details className="evidence">
      <summary>Supplied evidence · {run.context.evidence.length} blocks · {run.config.expansion}</summary>
      {run.context.evidence.map(e => <article key={e.id}>
        <strong>{e.match_ids.map(id => '#' + run.results.find(h => h.passage_id === id)!.rank).join(', ')}
          {' · '}{e.document_id}</strong>
        <small>Evidence {e.id}</small>
        <blockquote>{e.text}</blockquote>
        {e.spans.map(s => <small key={s.element_id}>{s.element_id} [{s.start}, {s.end})</small>)}
        {e.context_only.map(s => <small key={s.element_id + s.start}>Added context · {s.element_id} [{s.start}, {s.end})</small>)}
      </article>)}
    </details>}
    <ol className="hits">{run.results.map((hit, i) =>
      <Passage key={hit.rank} branches={run.branches} hit={hit} trace={run.context.decisions[i]}
        before={run.reranker?.movements[i].before_rank}
        previous={old.get(hit.passage_id)} comparing={!!previous} />)}</ol>
  </>
}

const examples: Record<string, string[]> = {
  'nous-fixture': ['training inference plain text passages', 'Which method retrieves evidence before generation?', 'inference time'],
  'nous-approved-papers': ['How can retrieval help a frozen language model?', 'When should a model retrieve more evidence?', 'Adaptive retrieval for complex questions'],
  'beir-scifact': ['How does sleep affect memory?', 'Physical activity and cardiovascular health', 'What factors influence cell growth?'],
}

function coverage(b: Bundle) {
  const n = b.passage_count.toLocaleString('en-US')
  if (b.dataset_id === 'beir-scifact') return b.document_count.toLocaleString('en-US') + ' titles and abstracts only'
  if (b.dataset_id === 'nous-approved-papers') {
    const excerpts = b.approved_count ?? b.passage_count
    return excerpts + ' approved excerpts from ' + b.document_count + ' papers' +
      (excerpts === b.passage_count ? '' : ' · ' + n + ' passages')
  }
  if (b.bundle_alias.startsWith('u_')) return n + ' private passages · ' + (b.encoder ?? 'Lexical')
  return n + ' passages from ' + b.document_count + ' synthetic PDFs'
}

function Examples({ corpus, choose }: { corpus: Bundle; choose: (query: string) => void }) {
  if (corpus.bundle_alias.startsWith('u_')) return <p>Enter a query to search {corpus.name}.</p>
  return <section className="examples" aria-labelledby="examples">
    <div className="example-heading">
      <div>
        <h2 id="examples">Try an example</h2>
        <p>Choose a query to run with your current settings.</p>
      </div>
      <svg viewBox="0 0 144 86" aria-hidden="true" fill="none" strokeWidth="1.6" strokeLinejoin="round">
        <g stroke="#54806c">
          <rect x="58" y="9" width="53" height="64" rx="4" fill="#bad1bb" transform="rotate(16 85 41)" />
          <rect x="44" y="6" width="53" height="64" rx="4" fill="#e0ebd8" transform="rotate(3 71 38)" />
          <g transform="rotate(-11 56 45)">
            <rect x="26" y="11" width="55" height="68" rx="4" fill="#fffef9" />
            <path d="M36 25h21m-21 9h35m-35 8h30m-30 8h34m-34 8h26m-26 8h19" strokeLinecap="round"/>
          </g>
        </g>
        <g stroke="#174e40" strokeWidth="3">
          <circle cx="81" cy="47" r="19" fill="#fcfdf5" />
          <path d="M95 61l18 16" strokeWidth="7" strokeLinecap="round"/>
          <path d="M72 42h18m-18 9h13" stroke="#bc7c36" strokeWidth="4"/>
        </g>
      </svg>
    </div>
    {(examples[corpus.dataset_id] ?? []).map(q =>
      <button className="example" key={q} onClick={() => choose(q)}>{q}<span aria-hidden="true">↗</span></button>)}
  </section>
}

function Inspector({ catalog, corpus, select, refresh }: {
  catalog: Bundle[]; corpus: Bundle; select: (alias: string) => void; refresh: () => void
}) {
  const [mode, setMode] = useState<Run['config']['mode']>('lexical')
  const [runs, setRuns] = useState<Run[]>([])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  const input = useRef<HTMLInputElement>(null)
  const results = useRef<HTMLElement>(null)
  useEffect(() => () => current.current?.abort(), [])

  useEffect(() => {
    if (runs.length && window.matchMedia('(max-width: 760px)').matches) {
      results.current?.focus({ preventScroll: true })
      results.current?.scrollIntoView({ block: 'start' })
    }
  }, [runs])

  useEffect(() => {
    if (error) results.current?.querySelector('[role=alert]')?.scrollIntoView({ block: 'nearest' })
  }, [error])

  function resetRequest() {
    current.current?.abort()
    setPending(false)
    setError('')
  }

  function choose(query: string) {
    const field = input.current!
    field.value = query
    field.form!.requestSubmit()
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    resetRequest()
    const form = new FormData(event.currentTarget)
    const query = String(form.get('query')).trim()
    const paper = form.get('paper')
    if (!query || Array.from(query).length > 1024) {
      setError('Enter a query of 1 to 1,024 characters.')
      input.current?.focus()
      return
    }
    const rerank = form.get('rerank') === 'on'
    const k = Number(form.get('k'))
    if (mode === 'hybrid' && Number(form.get('depth')) < (rerank ? Math.max(k, 20) : k)) {
      setError(rerank ? 'Reranking requires depth of at least ' + Math.max(k, 20) + '.' :
        'Depth must be at least Top k. Increase depth or reduce Top k.')
      event.currentTarget.querySelector<HTMLInputElement>('[name=depth]')?.focus()
      return
    }
    const request = new AbortController()
    current.current = request
    setPending(true)
    try {
      const run = await search(corpus, {
        bundle_alias: corpus.bundle_alias, query, mode,
        dense_backend: mode === 'lexical' ? null : form.get('engine') as Engine,
        component_depth: mode === 'hybrid' ? Number(form.get('depth')) : null,
        rrf_constant: mode === 'hybrid' ? Number(form.get('constant')) : null, document_ids: paper ? [String(paper)] : null,
        expansion: form.get('expansion') as Run['config']['expansion'],
        mmr_lambda: form.get('mmr') ? Number(form.get('mmr')) : null,
        k, rerank, context_tokens: Number(form.get('budget')),
      }, request.signal)
      if (!request.signal.aborted) {
        setRuns(last => [run, ...last.slice(0, 1)])
        if (document.activeElement?.closest('.examples')) results.current?.focus({ preventScroll: true })
      }
    } catch (err) {
      if (!request.signal.aborted && err instanceof StaleBundle) {
        setRuns([])
        refresh()
        return
      }
      if (!request.signal.aborted) setError(err instanceof TypeError || !(err instanceof Error)
        ? 'Search is unavailable. Check the local service and retry.' : err.message)
    } finally {
      if (!request.signal.aborted) setPending(false)
    }
  }

  return <div className="workspace">
    <form className="search" onSubmit={submit} onChange={resetRequest}>
      <div className="query">
        <svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" aria-hidden="true">
          <circle cx="10" cy="10" r="7"/><path d="M15.5 15.5L21 21" strokeLinecap="round"/>
        </svg>
        <input type="search" name="query" ref={input} required aria-label="Query" placeholder="Ask a question or search for terms…" />
        <button className="run-search" type="submit">{pending ? 'Searching…' : runs.length ? 'Run again' : 'Run search'} <span aria-hidden="true">→</span></button>
      </div>
      <div className="library">
        <h2>
          <svg width="19" height="19" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
            <path d="M2 6h4m4 0h8M2 14h8m4 0h4"/><circle cx="8" cy="6" r="2"/><circle cx="12" cy="14" r="2"/>
          </svg>Search settings
        </h2>
        <div>
          <label>Collection<select value={corpus.bundle_alias} onChange={e => select(e.target.value)}>
            {catalog.map(b => <option key={b.bundle_alias} value={b.bundle_alias}>{b.name ?? names[b.dataset_id] ?? b.bundle_alias}</option>)}
          </select></label>
          <p className="hint">{coverage(corpus)}</p>
        </div>
        {corpus.papers.length > 0 && <label>Paper<select key={corpus.bundle_alias} name="paper">
          <option value="">All papers</option>
          {corpus.papers.map(p => <option key={p.id} value={p.id}>{p.title}</option>)}
        </select></label>}
        <div className="method">
          <label>Retrieval mode<select disabled={corpus.modes.length === 1} value={mode} onChange={e =>
            setMode(e.target.value as Run['config']['mode'])}>
            {corpus.modes.map(m => <option key={m} value={m}>{modeNames[m]}</option>)}
          </select></label>
          <p className="hint">{corpus.modes.length === 1 ? 'Add encoder vectors to enable dense and hybrid search.' :
            { lexical: 'BM25 ranks matches to your search terms.', dense: 'The selected encoder ranks passages by cosine similarity.',
              hybrid: 'Combine lexical and dense ranks. Depth must be at least Top k.' }[mode]}</p>
        </div>
        {mode !== 'lexical' && <label>Dense backend<select name="engine" defaultValue="numpy">
          {corpus.dense_backends.map(b => <option value={b} key={b}>{engines[b]}</option>)}
        </select></label>}
        {mode === 'hybrid' && <div className="limits">
          <label>Depth<input name="depth" type="number" min="1" max="100" required defaultValue="20" /></label>
          <label>RRF constant<input name="constant" type="number" min="1" max="1000" required defaultValue="60" /></label>
        </div>}
        <label>Evidence expansion<select name="expansion" defaultValue="flat">
          <option value="flat">Matches only</option>
          <option value="neighbors">Adjacent passages</option>
          <option value="parent">Parent with fallback</option>
        </select></label>
        {corpus.modes.includes('dense') && <label>MMR weight (optional)
          <input name="mmr" type="number" min="0" max="1" step="any" placeholder="Off · 0 to 1" />
        </label>}
        <label>Reranking<select name="rerank" defaultValue="off">
          <option value="off">Off</option>
          <option value="on">MiniLM cross-encoder</option>
        </select></label>
        <div>
          <div className="limits">
            <label>Top k<input name="k" type="number" min="1" max="50" required defaultValue="5" /></label>
            <label>Token budget<input name="budget" type="number" min="10" max="32768" required defaultValue="1024" /></label>
          </div>
          <p className="hint">Top k limits the ranking. The budget limits what fits in context.</p>
        </div>
      </div>
    </form>
    <section className="results" aria-label="Search results" tabIndex={-1} ref={results}>
      {error && <div className="error" role="alert">{error}{runs.length > 0 && ' Showing the last successful run.'}</div>}
      <div role="status" className="sr-only">{pending ? 'Searching…' : runs.length ?
        runs[0].results.length + ' ranked, ' + runs[0].context.supplied_ids.length + ' selected' : ''}</div>
      {runs.length > 0 ? <Ranking key={runs[0].request_id} run={runs[0]} previous={runs[1]} /> :
        <Examples corpus={corpus} choose={choose} />}
    </section>
  </div>
}

export function SearchLab() {
  const [catalog, setCatalog] = useState<Bundle[]>([])
  const [alias, select] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  const refresh = () => setAttempt(n => n + 1)
  const corpus = catalog.find(item => item.bundle_alias === alias) ?? catalog[0]

  useEffect(() => {
    // The local API can rebuild or remove a collection while this tab stays open.
    // Keep at most one read in flight and pause entirely when the tab is hidden.
    let request: AbortController
    let timer: number
    async function check() {
      window.clearTimeout(timer)
      request?.abort()
      if (document.hidden) return
      request = new AbortController()
      const { signal } = request
      try {
        const items = await loadCatalog(signal)
        if (signal.aborted) return
        setCatalog(items)
        select(previous => items.some(b => b.bundle_alias === previous) ? previous : items[0].bundle_alias)
        setError('')
      } catch (err) {
        if (!signal.aborted) setError(err instanceof Error && !(err instanceof TypeError)
          ? err.message : 'Check the local service.')
      } finally {
        if (!signal.aborted) timer = window.setTimeout(check, 2000)
      }
    }
    check()
    window.addEventListener('focus', check)
    document.addEventListener('visibilitychange', check)
    return () => {
      window.removeEventListener('focus', check)
      document.removeEventListener('visibilitychange', check)
      window.clearTimeout(timer)
      request?.abort()
    }
  }, [attempt])

  return <main className="lab">
    <h1>Retrieval Lab</h1>
    <p className="intro">Compare rankings, inspect sources and see which passages fit your context budget.</p>
    {error ? <div className="error" role="alert">Search unavailable. {error} <button onClick={refresh}>Retry</button></div>
      : corpus ? <Inspector key={[corpus.bundle_alias, corpus.bundle_id, ...corpus.modes, ...corpus.dense_backends].join('/')}
          catalog={catalog} corpus={corpus} select={select} refresh={refresh} />
        : <p role="status">Loading collections…</p>}
  </main>
}
