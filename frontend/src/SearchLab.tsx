import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { loadCatalog, search, vectorMessages, StaleBundle, type Bundle, type Hit, type Run } from './searchApi'
import { Icon } from './Icon'

const names: Record<string, string> = {
  'nous-fixture': 'Synthetic papers', 'nous-approved-papers': 'Approved papers', 'beir-scifact': 'BEIR SciFact',
}

function Source({ hit, expanded = false, children }: { hit: Hit; expanded?: boolean; children?: ReactNode }) {
  const loc = hit.locator
  const credit = hit.attribution
  if (loc.kind === 'pdf_slices') {
    const source = '/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source'
    const pages = [...new Set(loc.spans.flatMap(s => s.locations.flatMap(l => l.page ? [l.page] : [])))]
    return <>
      {(pages.length ? pages : [null]).map(page =>
        <a key={page ?? 0} className="source" target="_blank" rel="noreferrer" href={source + (page ? '#page=' + page : '')}>
        Open private PDF{page ? ' at page ' + page : ''} ↗
      </a>)}
      <details className="source-info"><summary>Source details</summary>
        {children}
        <blockquote>{hit.text}</blockquote>
        <small>{hit.document_id}{!expanded && ' · Passage ' + hit.passage_id}</small>
        <p>Revision {loc.revision} · {typeof credit === 'string' && credit}</p>
        {!expanded && <small>Content SHA-256 {hit.content_sha256}</small>}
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
      {children}
      <blockquote>{hit.text}</blockquote>
      <small>{hit.document_id}{!expanded && ' · Passage ' + hit.passage_id}</small>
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
      {!expanded && <small>Content SHA-256 {hit.content_sha256}</small>}
    </details>
  </>
}

type Decision = Run['context']['decisions'][number]
function membership(d: Decision) {
  return d.evidence_id ? 'Selected' : d.decision === 'counter_unavailable' ? 'Unpacked' : 'Omitted'
}

const engines = { 'qdrant-exact': 'Qdrant exact', qdrant: 'Qdrant approximate' }
type Engine = keyof typeof engines
const modeNames = { lexical: 'Lexical · BM25', dense: 'Dense · Cosine', hybrid: 'Hybrid RRF' }

function Passage({ hit, trace, previous, comparing, branches, before, block }: {
  block: number
  branches: Run['branches']
  before?: number
  hit: Hit; trace: Decision; previous?: Decision; comparing: boolean
}) {
  const title = typeof hit.attribution === 'string' ? hit.title : hit.attribution.title
  const selected = !!trace.evidence_id
  return <li className="hit" data-passage-id={hit.passage_id}>
    <div className="hit-head">
      <strong>#{hit.rank}</strong>
      <h3>{title ?? hit.document_id}</h3>
      <span className={selected ? 'selected' : 'omitted'}>{membership(trace)}</span>
    </div>
    <div className="excerpt">
      <p>{hit.locator.kind === 'dataset_record' && hit.title && hit.text.startsWith(hit.title + '\n')
        ? hit.text.slice(hit.title.length).trimStart() : hit.text}</p>
    </div>
    <Source hit={hit}>
      <code title={'Score ' + hit.score}>{before ? 'From #' + before + ' · Logit' : 'Score'} {Number(hit.score.toPrecision(6))}</code>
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
      {trace.attempts.map(a => <p className="reason" key={a.proposal}>
        {a.proposal === 'core' ? 'Packing · core' : a.proposal} · {a.reason.replaceAll('_', ' ')}
        {a.tokens_before !== null && ' · ' + a.tokens_before + ' tokens before'}
        {a.trial_tokens !== null && ' · ' + a.trial_tokens + ' tokens if added'}
      </p>)}
      {trace.duplicate_of && <small>Same text as {trace.duplicate_of}</small>}
      {trace.evidence_id && <small>Supplied in block [{block}] · Evidence {trace.evidence_id}</small>}
    </Source>
  </li>
}

function saveRun(run: Run, full = false) {
  const { request_id, bundle_id, timings_ms, retrieval_ms, packing_ms, context, config } = run
  const { query: _query, document_ids: _documents, ...settings } = config
  const output = full ? run : { request_id, bundle_id, timings_ms, retrieval_ms, packing_ms, settings,
    ranked: run.results.length, selected: context.supplied_ids.length, tokens: context.used_tokens }
  const link = document.createElement('a')
  link.download = 'nous-' + run.request_id + '.json'
  link.href = URL.createObjectURL(new Blob([JSON.stringify(output)], { type: 'application/json' }))
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

// Follow the recorded IDs. Branch rank alone cannot establish a fused rank.
function candidateOutcomes(run: Run) {
  const outcomes = new Map<string, string>()
  if (run.config.mode === 'hybrid') {
    const excluded = run.reranker ? 'Outside the reranking pool after fusion' : 'Below top ' + run.config.k + ' after fusion'
    for (const rows of Object.values(run.branches)) {
      for (const row of rows) outcomes.set(row.passage_id, excluded)
    }
  }
  for (const m of run.reranker?.movements ?? []) {
    outcomes.set(m.passage_id, 'Reranked #' + m.after_rank + ' · below top ' + run.config.k)
  }
  for (const d of run.context.decisions) {
    outcomes.set(d.passage_id, 'Final #' + d.rank + ' · ' + membership(d))
  }
  return outcomes
}

function Budget({ run, label }: { run: Run; label: string }) {
  const { used_tokens, cap_tokens, supplied_ids } = run.context
  return <span className="usage">
    <strong>{label}</strong>
    <span>{run.results.length} ranked <span className="dot">·</span> {supplied_ids.length} selected</span>
    {used_tokens === null ? <span>Ranking only</span> : <>
      <span>{used_tokens.toLocaleString('en-US')} / {cap_tokens.toLocaleString('en-US')} tokens</span>
      <progress aria-label={label + ' context tokens used'} max={cap_tokens} value={used_tokens} />
    </>}
  </span>
}

function RewriteDetails({ run }: { run: Run }) {
  const r = run.rewrite
  return <p className="run-meta">Query rewriting · {r.requested ? <>
    {r.status === 'fallback' ? 'Original used (' + r.reason!.replaceAll('_', ' ') + ')' : r.applied ? 'Applied' : 'Unchanged'}
    {' · '}{r.latency_ms.toFixed(2)} ms · {r.model} · {r.prompt_version}
    {r.applied && <><br />Retrieval query · “{r.effective_query}”</>}
  </> : 'Off'}</p>
}

function Summary({ run, outcomes }: { run: Run; outcomes: Map<string, string> }) {
  const c = run.config
  return (
    <details className="run-details">
      <summary>Run details</summary>
      <p className="run-query">“{c.query}”</p>
      <RewriteDetails run={run} />
      <p className="run-meta">{modeNames[c.mode]}{c.dense_backend && ' · ' + engines[c.dense_backend]}
        {c.mode === 'hybrid' && ' · depth ' + c.component_depth + ' · constant ' + c.rrf_constant}
        {run.reranker && ' · MiniLM reranked ' + run.reranker.movements.length + ' candidates'}
        {' · '}{names[run.dataset_id] ?? run.dataset_id} · {c.document_ids?.[0] ?? 'All documents'}
        {' · k = '}{c.k} · {run.results.length} ranked · {run.context.supplied_ids.length} selected</p>
      <p><strong>Candidate retrieval</strong> · {outcomes.size} distinct {outcomes.size === 1 ? 'passage' : 'passages'} across the returned lists.
        {' '}A paper filter applies before retrieval.</p>
      {c.mode === 'hybrid' && <p><strong>Fusion</strong> · RRF adds 1 / ({c.rrf_constant} + rank) for each
        list containing a passage. A missing entry contributes zero.</p>}
      {Object.entries(run.branches).map(([name, rows]) => <details key={name}>
        <summary>{name === 'lexical' ? 'BM25' : 'Cosine'} candidates · {rows.length}</summary>
        {rows.map(h => <small key={h.passage_id}>#{h.rank} · {h.score} {h.contribution !== null && '· RRF +' + h.contribution}
          {' · '}{outcomes.get(h.passage_id)} · {h.passage_id}</small>)}
      </details>)}
      {run.reranker ? <>
        <p><strong>Reranking</strong> · MiniLM rescores the first {run.reranker.movements.length} candidates before the cutoff.</p>
        <p>Pool rank → reranked position · raw MiniLM logit</p>
        <small>{run.reranker.model} · {run.reranker.revision}</small>
        {run.reranker.movements.map(m => <small key={m.passage_id}>
          #{m.before_rank} → #{m.after_rank} · {m.score.toFixed(4)} · {m.after_rank > c.k ? 'Below cutoff' : 'Kept'} · {m.passage_id}
        </small>)}
      </> : <p><strong>Reranking</strong> · Off</p>}
      <p><strong>Final ranking</strong> · Top {c.k} kept {run.results.length} {run.results.length === 1 ? 'passage' : 'passages'}.
        Only final matches enter packing.</p>
      <p><strong>Packing</strong> · {c.expansion === 'flat' ? 'Matches only' : c.expansion === 'parent' ? 'Parent with fallback' : 'Adjacent passages'}.
        The budget covers the entire JSON envelope and special tokens.
        {run.mmr && ' MMR changes the order of packing attempts while preserving ranks.'}</p>
      <p>Retrieval {run.retrieval_ms.toFixed(2)} ms · Packing {run.packing_ms.toFixed(2)} ms</p>
      <p>{Object.entries(run.timings_ms).map(([stage, ms]) => stage + ' ' + ms.toFixed(2) + ' ms').join(' · ')}</p>
      {run.encoder && <small>{run.encoder.model} · {run.encoder.revision}</small>}
      {run.qdrant && <small>Collection {run.qdrant.collection} · {run.qdrant.exact ? 'Exact' : 'ef ' + run.qdrant.ef}</small>}
      <small>Counter revision {run.context.counter_revision}</small>
      {run.mmr && <p>MMR λ {c.mmr_lambda} · Packing order {run.mmr.map(id =>
        '#' + run.results.find(h => h.passage_id === id)!.rank).join(', ')}</p>}

      <small>Request {run.request_id}</small>
      <small>Dataset {run.dataset_id} · {c.bundle_alias}</small>
      <small>Bundle {run.bundle_id}</small>
      <button className="save-run" onClick={() => saveRun(run)}>Save run JSON (redacted)</button>
      <details><summary>Include private text…</summary>
        <p>The full export contains your original and retrieval queries, paper details and retrieved text. Keep it private.</p>
        <button className="save-run" onClick={() => saveRun(run, true)}>Save full text JSON</button>
      </details>
    </details>
  )
}

function Evidence({ run }: { run: Run }) {
  return run.context.evidence.map((e, i) => {
    const hits = e.match_ids.map(id => run.results.find(h => h.passage_id === id)!)
    const citedBy = run.answer?.claims.flatMap((claim, index) => claim.evidence_ids.includes(e.id) ? [index + 1] : [])
    const first = hits[0]
    const title = typeof first.attribution === 'string' ? first.title : first.attribution.title
    return <article key={e.id} id={'evidence-' + e.id}>
      <strong>[{i + 1}] {title ?? e.document_id}</strong>
      {!!run.answer?.claims.length && <p className="hint">{citedBy?.length
        ? 'Cited by ' + (citedBy.length === 1 ? 'claim ' : 'claims ') + citedBy.join(', ')
        : 'Supplied but uncited'}</p>}
      {e.section_paths.map((path, j) => <p className="hint" key={j}>{path.join(' › ')}</p>)}
      {hits.map(h => <div key={h.passage_id}>
        <p className="hint">Matched passage #{h.rank}</p>
        <blockquote>{h.text}</blockquote>
      </div>)}
      {e.context_only.length > 0 && <><p className="hint">Supplied with expanded context</p><blockquote>{e.text}</blockquote></>}
      <Source expanded hit={{ ...first, locator: e.locator, text: e.text }} />
      <details><summary>Evidence mapping</summary>
        <small>Evidence {e.id}</small>
        <small>Revision {e.revision} · Extraction {e.extraction_id}</small>
        {e.spans.map(s => <small key={s.element_id}>{s.element_id} [{s.start}, {s.end})</small>)}
        {e.context_only.map(s => <small key={s.element_id + s.start}>Added context · {s.element_id} [{s.start}, {s.end})</small>)}
      </details>
    </article>
  })
}

function Answer({ run }: { run: Run }) {
  if (!run.answer) return null
  const { status, claims, model, estimated_input_tokens, input_tokens, output_tokens } = run.answer
  const message = {
    supported: 'Cited answer', partial: 'Partial answer', insufficient: 'Insufficient evidence to answer.',
    missing_key: 'No server key configured. Nothing was sent.', unavailable: 'The optional Google SDK is unavailable.',
    timeout: 'The answer request timed out.', quota: 'The provider quota was reached.',
    no_evidence: 'No evidence to send.', limit: 'The answer exceeded the request limits.',
    malformed: 'The answer format was invalid.', invalid_citation: 'The answer cited evidence outside this run.',
    provider_error: 'The answer provider could not complete this request.',
  }[status]
  return <section className="examples answer">
    <h2>{message}</h2>
    {claims.length > 0 && <p className="hint">Citation IDs match supplied blocks. Read each block to check whether it supports the claim.</p>}
    {claims.map((claim, i) => <p key={i}><strong>Claim {i + 1}</strong> · {claim.text} {claim.evidence_ids.map(id =>
      <a key={id} href={'#evidence-' + id}>[{run.context.evidence.findIndex(e => e.id === id) + 1}] </a>)}</p>)}
    {estimated_input_tokens !== null && <small>{model} · {input_tokens ?? estimated_input_tokens} {
      input_tokens === null ? 'estimated ' : ''}input tokens{output_tokens !== null && ' · ' + output_tokens + ' output tokens'}</small>}
  </section>
}

function ExploreResult({ run, inspect }: { run: Run; inspect: (run: Run) => void }) {
  return <>
    <div className="results-title"><h2>Evidence</h2>
      <button className="save-run" onClick={() => inspect(run)}>Inspect in Lab →</button></div>
    <p className="run-query">“{run.config.query}”</p>
    <p className="run-meta">{run.results.length} matches · {run.context.evidence.length} evidence blocks · {
      run.context.used_tokens ?? 'unknown'} / {run.context.cap_tokens} tokens</p>
    {run.rewrite.requested && <details>
      <summary>{run.rewrite.reason ? 'Rewrite unavailable · original used' : 'Gemini query details'}</summary>
      <RewriteDetails run={run} />
    </details>}
    <Answer run={run} />
    {run.context.evidence.length ? <section className="evidence"><Evidence run={run} /></section>
      : <p className="notice">{!run.results.length ? 'No matching passages. Try another question or filter.' :
        run.context.status === 'counter_unavailable' ? 'Ranking only. Install the pinned MiniLM tokenizer to assemble evidence.' :
        'No passage fits the budget. Inspect in Lab to adjust it.'}</p>}
  </>
}

function Ranking({ run, previous }: { run: Run; previous?: Run }) {
  const outcomes = candidateOutcomes(run)
  const old = new Map(previous?.context.decisions.map(d => [d.passage_id, d]))
  const ids = new Set(run.results.map(h => h.passage_id))
  const dropped = previous?.context.decisions.filter(d => !ids.has(d.passage_id)) ?? []
  return <>
    <div className="results-title"><h2>Ranked passages</h2><span>Top k {run.config.k}</span></div>
    <Budget run={run} label="Current run" />
    {run.context.used_tokens === null && <p className="notice">Ranking only. Install the pinned MiniLM tokenizer to assemble evidence.</p>}
    {previous && <details className="previous">
      <summary><Budget run={previous} label="Previous run" /></summary>
      <p className="hint">Same build only. Lab matches passage IDs across the last two successful runs.
        Changing collections or rebuilding with a new digest clears the comparison.</p>
      <p>Changed settings · {Object.entries(run.config)
        .filter(([key, value]) => JSON.stringify(previous.config[key as keyof Run['config']]) !== JSON.stringify(value))
        .map(([key]) => key.replaceAll('_', ' ')).join(', ') || 'None'}</p>
      <Summary run={previous} outcomes={candidateOutcomes(previous)} />
      <ol>{previous.results.map((h, i) =>
        <li key={i}>{membership(previous.context.decisions[i])} · {h.document_id}<small>{h.passage_id}</small></li>)}</ol>
    </details>}
    <Summary run={run} outcomes={outcomes} />
    {dropped.length > 0 && <details className="dropped">
      <summary>{dropped.length} left the ranking</summary>
      {dropped.map(d => <div key={d.rank}>
        <p className="hint">Previously #{d.rank} · {membership(d)} → {outcomes.get(d.passage_id) ?? 'Absent from current candidate lists'}</p>
        <p>{previous?.results[d.rank - 1].text}</p>
        <small>{d.passage_id}</small>
      </div>)}
    </details>}
    {!run.results.length ? <p className="notice">No matching passages. Try different terms or a wider scope.</p> :
      run.context.used_tokens !== null && !run.context.supplied_ids.length && <p className="notice">No passages selected. Increase the token budget to fit a passage.</p>}
    <Answer run={run} />
    {run.context.evidence.length > 0 && <details className="evidence" open={!!run.answer?.claims.length}>
      <summary>Supplied evidence<span> · {run.context.evidence.length} blocks · {run.config.expansion}</span></summary>
      <p className="hint">Selected passages can share a block. Bracketed numbers identify blocks in this run.
        A claim can cite a block only if it was supplied.</p>
      <Evidence run={run} />
    </details>}
    <ol className="hits">{run.results.map((hit, i) =>
      <Passage key={hit.rank} branches={run.branches} hit={hit} trace={run.context.decisions[i]}
        block={run.context.evidence.findIndex(e => e.id === run.context.decisions[i].evidence_id) + 1}
        before={run.reranker?.movements[i].before_rank}
        previous={old.get(hit.passage_id)} comparing={!!previous} />)}</ol>
  </>
}

const examples: Record<string, string[]> = {
  'nous-fixture': ['training inference plain text passages', 'Which method retrieves evidence before generation?', 'inference time'],
  'nous-approved-papers': ['Why does RETRO precompute its nearest neighbors?', 'When should a model retrieve more evidence?', 'Adaptive retrieval for complex questions'],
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
    <h2 id="examples">Examples</h2>
    {(examples[corpus.dataset_id] ?? []).map((q, i) =>
      <button className="example" key={q} onClick={() => choose(q)}>
        <Icon name={(['book', 'layers', 'nodes'] as const)[i]} />{q}<Icon name="open" />
      </button>)}
  </section>
}

type Workspace = {
  onRewrite: (enabled: boolean) => void
  explore: boolean; initial?: Run; inspect: (run: Run) => void
}

function Inspector({ catalog, corpus, select, refresh, explore, initial, inspect, onRewrite }: Workspace & {
  catalog: Bundle[]; corpus: Bundle; select: (alias: string) => void; refresh: () => void
}) {
  const hybrid = explore && corpus.modes.includes('hybrid') && corpus.dense_backends.includes('qdrant-exact')
  // A transferred run describes past consent. New searches start local in each view and collection.
  const [consent, setConsent] = useState(false)
  const rewrite = !!corpus.rewrite_available && consent
  useEffect(() => {
    onRewrite(rewrite)
    return () => onRewrite(false)
  }, [rewrite, onRewrite])
  const initialMode = initial?.config.mode
  const [selected, setMode] = useState<Run['config']['mode']>(
    initialMode && corpus.modes.includes(initialMode) && (!initial?.config.dense_backend ||
      corpus.dense_backends.includes(initial.config.dense_backend)) ? initialMode : 'lexical')
  const mode = explore ? (hybrid ? 'hybrid' : 'lexical') : selected
  const unavailable = !corpus.modes.includes(mode)
  const [engine, setEngine] = useState<Engine>(initial?.config.dense_backend ?? 'qdrant-exact')
  const [mmr, setMmr] = useState('')
  const [runs, setRuns] = useState<Run[]>(initial ? [initial] : [])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  const [draft, setDraft] = useState(false)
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
    if (unavailable || (mmr && !corpus.modes.includes('dense'))) {
      setError('Vector search is unavailable. Choose lexical mode and clear MMR, or retry when Qdrant recovers.')
      return
    }
    const rerank = form.get('rerank') === 'on'
    const k = explore ? 5 : Number(form.get('k'))
    const depth = explore ? 20 : Number(form.get('depth'))
    if (mode === 'hybrid' && depth < (rerank ? Math.max(k, 20) : k)) {
      setError(rerank ? 'Reranking requires depth of at least ' + Math.max(k, 20) + '.' :
        'Depth must be at least Top k. Increase depth or reduce Top k.')
      const field = event.currentTarget.querySelector<HTMLInputElement>('[name=depth]')!
      field.closest('details')!.open = true
      field.focus()
      return
    }
    await execute({
      bundle_alias: corpus.bundle_alias, query, mode,
      dense_backend: mode === 'lexical' ? null : explore ? 'qdrant-exact' : engine,
      component_depth: mode === 'hybrid' ? depth : null,
      rrf_constant: mode === 'hybrid' ? (explore ? 60 : Number(form.get('constant'))) : null,
      document_ids: paper ? [String(paper)] : null,
      expansion: explore ? 'parent' : form.get('expansion') as Run['config']['expansion'],
      mmr_lambda: mmr ? Number(mmr) : null,
      k, rerank, context_tokens: explore ? 1024 : Number(form.get('budget')),
      generate: false, rewrite,
    })
  }

  async function execute(config: Run['config'], reuse?: Run['rewrite']) {
    resetRequest()
    const request = new AbortController()
    current.current = request
    setPending(true)
    try {
      const run = await search(corpus, config, request.signal, reuse)
      if (!request.signal.aborted) {
        setDraft(false)
        setRuns(last => [run, ...last.slice(0, 1)])
        if (document.activeElement?.closest('.examples')) results.current?.focus({ preventScroll: true })
      }
    } catch (err) {
      if (!request.signal.aborted && err instanceof StaleBundle) {
        setRuns([])
        setError(err.message)
        refresh()
        return
      }
      if (!request.signal.aborted) setError(err instanceof TypeError || !(err instanceof Error)
        ? 'Search is unavailable. Check the local service and retry.' : err.message)
    } finally {
      if (!request.signal.aborted) setPending(false)
    }
  }

  const toggle = <div className="rewrite">
    <label><input type="checkbox" checked={rewrite} disabled={!corpus.rewrite_available}
      aria-describedby="rewrite-info" onChange={e => {
        resetRequest()
        setDraft(true)
        setConsent(e.target.checked)
      }} />Query rewriting</label>
    <p className="hint" id="rewrite-info">{corpus.rewrite_available
      ? 'Rewriting sends only your question to Gemini for searches in this view and collection. Keep sensitive information off the free tier.'
      : 'Gemini is unavailable. Searches stay local.'}</p>
  </div>
  const action = <button className="run-search" type="submit">
    {pending ? 'Searching…' : explore ? 'Search' : runs.length ? 'Run again' : 'Run search'}<Icon name="arrow" />
  </button>
  return <>
    <form className="search" onSubmit={submit} onChange={() => { resetRequest(); setDraft(true) }}>
      <div className="query">
        {!explore && <Icon name="search" />}
        <input type="search" name="query" defaultValue={initial?.config.query} ref={input} required
          aria-label="Query" placeholder="Search for a term or ask a question…" />
        {!explore && action}
      </div>
      <div className="filters">
        <label className="filter" title={coverage(corpus)}>
          <Icon name="folder" />
          <select aria-label="Collection" aria-describedby="coverage" value={corpus.bundle_alias} onChange={e => select(e.target.value)}>
            {catalog.map(b => <option key={b.bundle_alias} value={b.bundle_alias}>{b.name ?? names[b.dataset_id] ?? b.bundle_alias}</option>)}
          </select><Icon name="down" />
        </label>
        {corpus.papers.length > 0 && <label className="filter">
          <Icon name="file" />
          <select aria-label="Paper" name="paper" defaultValue={initial?.config.document_ids?.[0]}>
            <option value="">All papers</option>
            {corpus.papers.map(p => <option key={p.id} value={p.id}>{p.title}</option>)}
          </select><Icon name="down" />
        </label>}
        {explore ? <>
          <span className="mode">{hybrid ? 'Hybrid' : 'Lexical · BM25'}
            {hybrid && <span className={corpus.bundle_alias.startsWith('u_') ? '' : 'sr-only'}> · Qdrant exact</span>}
          </span>
          {action}
        </> : <label className="filter">
          <Icon name="layers" />
          <select aria-label="Retrieval mode" disabled={corpus.modes.length === 1 && !unavailable} value={mode}
            onChange={e => setMode(e.target.value as Run['config']['mode'])}>
            {unavailable && <option disabled value={mode}>{modeNames[mode]} · unavailable</option>}
            {corpus.modes.map(m => <option key={m} value={m}>{modeNames[m]}</option>)}
          </select>
          {corpus.modes.length > 1 && <Icon name="down" />}
        </label>}
      </div>
      {!explore && <details className="advanced" onInvalidCapture={e => { e.currentTarget.open = true }}>
        <summary><Icon name="settings" />Settings</summary>
        <div className="method">
          {runs.length > 0 && <p className="hint" id="coverage">{coverage(corpus)}</p>}
          <p className="hint">{corpus.modes.length === 1 ? 'Dense and hybrid search require a verified Qdrant build.' :
            { lexical: 'BM25 ranks matches to your search terms.', dense: 'The selected encoder ranks passages by cosine similarity.',
              hybrid: 'Combine lexical and dense ranks. Depth must be at least Top k.' }[mode]}</p>
          {mode !== 'lexical' && !unavailable && <label>Dense backend<select name="engine" value={engine}
            onChange={e => setEngine(e.target.value as Engine)}>
            {corpus.dense_backends.map(b => <option value={b} key={b}>{engines[b]}</option>)}
          </select></label>}
          {mode === 'hybrid' && <div className="limits">
            <label>Depth<input name="depth" type="number" min="1" max="100" required defaultValue="20" /></label>
            <label>RRF constant<input name="constant" type="number" min="1" max="1000" required defaultValue="60" /></label>
          </div>}
          <label>Evidence expansion<select name="expansion" defaultValue={initial?.config.expansion ?? 'flat'}>
            <option value="flat">Matches only</option>
            <option value="neighbors">Adjacent passages</option>
            <option value="parent">Parent with fallback</option>
          </select></label>
          {(corpus.modes.includes('dense') || mmr) && <label>MMR weight (optional)
            <input name="mmr" type="number" value={mmr} onChange={e => setMmr(e.target.value)} min="0" max="1" step="any" placeholder="Off · 0 to 1" />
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
          {toggle}
        </div>
      </details>}
    </form>
    {corpus.vector_error && <p className="hint">Lexical search only. {vectorMessages[corpus.vector_error]}</p>}
    {explore ? <details className="preset">
      <summary title="Collection coverage and query rewriting">Top 5 · 1,024 tokens · Parent expansion</summary>
      <p id="coverage">{coverage(corpus)}{hybrid && ' · Qdrant exact'}</p>
      {toggle}
    </details> : !runs.length && <p className="hint" id="coverage">{coverage(corpus)}</p>}
    <section className="results" aria-label="Search results" tabIndex={-1} ref={results}>
      {error && <div className="error" role="alert">{error}{runs.length > 0 && ' Showing the last successful run.'}</div>}
      <div role="status" className="sr-only">{pending ? 'Searching…' : runs.length ?
        runs[0].results.length + ' ranked, ' + runs[0].context.supplied_ids.length + ' selected' : ''}</div>
      {draft && runs.length > 0 && <p className="hint">Showing the last completed search for “{runs[0].config.query}”. Submit to apply your changes.</p>}
      {explore && !draft && runs[0]?.context.evidence.length > 0 && !runs[0].answer && <div className="notice">
        <p>Optional answer for “{runs[0].config.query}”</p>
        <p className="hint">This reruns the displayed search and sends its question and selected evidence to Google Gemini, including any private passages. The PDF stays local.</p>
        <button className="save-run" disabled={pending} onClick={() =>
          execute({ ...runs[0].config, generate: true }, runs[0].rewrite.requested ? runs[0].rewrite : undefined)}>
          Send to Google and answer
        </button>
      </div>}
      {runs.length > 0 ? explore ? <ExploreResult run={runs[0]} inspect={inspect} /> : <Ranking key={runs[0].request_id} run={runs[0]} previous={runs[1]} /> :
        <Examples corpus={corpus} choose={choose} />}
    </section>
  </>
}

export function SearchLab({ alias, select, explore, initial, inspect, library, onRewrite }: Workspace & {
  alias: string; select: (alias: string) => void; library: () => void
}) {
  const [catalog, setCatalog] = useState<Bundle[]>([])
  const [seed, clearSeed] = useState(initial)
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  const refresh = () => setAttempt(n => n + 1)
  const corpus = catalog.find(item => item.bundle_alias === alias)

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
        if (!items.some(b => b.bundle_alias === alias)) select(items[0].bundle_alias)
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
  }, [attempt, alias, select])

  useEffect(() => { if (catalog.length) clearSeed(undefined) }, [catalog])

  return <main className={explore ? 'explore' : 'lab'}>
    <h1>{explore ? 'Explore' : 'Retrieval Lab'}</h1>
    <p className="intro">{explore ? 'Find passages and open the original source.' :
      'Compare rankings and see which passages fit the token budget.'}</p>
    {error ? <div className="error" role="alert">Search unavailable. {error} <button onClick={refresh}>Retry</button> · <button onClick={library}>Open Library</button></div>
      : corpus ? <Inspector key={corpus.bundle_alias + '/' + corpus.bundle_id}
          initial={seed?.bundle_id === corpus.bundle_id && seed.config.bundle_alias === alias ? seed : undefined}
          onRewrite={onRewrite} explore={explore} inspect={inspect} catalog={catalog} corpus={corpus} select={select} refresh={refresh} />
        : <p role="status">Loading collections…</p>}
  </main>
}
