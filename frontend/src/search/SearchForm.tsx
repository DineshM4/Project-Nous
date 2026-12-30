import limits from '../limits.json'
import { useEffect, useState, type FormEvent, type RefObject } from 'react'
import type { Bundle, Run } from '../api/search'
import { candidatePool, vectorMessages } from '../api/shared'
import { datasetNames, descriptions, paperTitle } from '../collectionNames'
import { Icon } from '../Icon'
import { engines, modeNames, type Engine } from './labels'

const examples: Record<string, string[]> = {
  'nous-fixture': ['training inference plain text passages', 'Which method retrieves evidence before generation?', 'inference time'],
  'nous-approved-papers': ['Why does RETRO precompute its nearest neighbors?', 'How fast can RETRO search its database?', 'How does soft context compression reduce cost?'],
  'beir-scifact': ['How does sleep affect memory?', 'Physical activity and cardiovascular health', 'What factors influence cell growth?'],
}

function coverage(b: Bundle, explore: boolean) {
  if (explore) return descriptions.get(b.bundle_alias) ?? 'Search the PDFs you added to this collection.'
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

export function Examples({ corpus, choose, explore }: { corpus: Bundle; explore: boolean; choose: (query: string) => void }) {
  if (corpus.bundle_alias.startsWith('u_')) return <p>Ask a question about {corpus.name}.</p>
  const questions = explore && corpus.dataset_id === 'nous-fixture'
    ? ['How long are the passages Alpha retrieves?', 'When does Beta retrieve information?', 'How does Alpha train its retriever?']
    : examples[corpus.dataset_id] ?? []
  return <section className="examples" aria-labelledby="examples">
    <h2 id="examples">Examples</h2>
    {questions.map((q, i) =>
      <button className="example" key={q} onClick={() => choose(q)}>
        <Icon name={(['book', 'layers', 'nodes'] as const)[i]} />{q}<Icon name="open" />
      </button>)}
  </section>
}

type FormProps = {
  catalog: Bundle[]
  corpus: Bundle
  select: (alias: string) => void
  explore: boolean
  initial?: Run
  onGemini: (enabled: boolean) => void
  input: RefObject<HTMLInputElement | null>
  hasRun: boolean
  pending: boolean
  onEdit: () => void
  reject: (message: string) => void
  execute: (config: Run['config']) => Promise<void>
}

export function SearchForm({ catalog, corpus, select, explore, initial, onGemini, input, hasRun,
  pending, onEdit, reject, execute }: FormProps) {
  const hybrid = explore && corpus.modes.includes('hybrid') && corpus.dense_backends.includes('qdrant-exact')
  // A transferred run describes past consent. New searches start local in each view and collection.
  const [consent, setConsent] = useState(false)
  const rewrite = !explore && !!corpus.rewrite_available && consent
  useEffect(() => {
    onGemini(explore ? !!corpus.rewrite_available : rewrite)
    return () => onGemini(false)
  }, [explore, corpus.rewrite_available, rewrite, onGemini])
  const initialMode = initial?.config.mode
  const [selected, setMode] = useState<Run['config']['mode']>(
    initialMode && corpus.modes.includes(initialMode) && (!initial?.config.dense_backend ||
      corpus.dense_backends.includes(initial.config.dense_backend)) ? initialMode : 'lexical')
  const mode = explore ? (hybrid ? 'hybrid' : 'lexical') : selected
  const unavailable = !corpus.modes.includes(mode)
  const [engine, setEngine] = useState<Engine>(initial?.config.dense_backend ?? 'qdrant-exact')
  const [rerank, setRerank] = useState(false)
  const [mmr, setMmr] = useState('')
  const [poolSize, setPoolSize] = useState('')

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const query = String(form.get('query')).trim()
    const paper = form.get('paper')
    if (!query || Array.from(query).length > limits.queryLength) {
      reject('Enter a query of 1 to ' + limits.queryLength.toLocaleString('en-US') + ' characters.')
      input.current?.focus()
      return
    }
    if (unavailable || (mmr && !corpus.modes.includes('dense'))) {
      reject('Vector search is unavailable. Choose lexical mode and clear MMR, or retry when Qdrant recovers.')
      return
    }
    const k = explore ? 5 : Number(form.get('k'))
    const depth = explore ? 20 : Number(form.get('depth'))
    if (mode === 'hybrid' && depth < candidatePool(k, rerank)) {
      reject(rerank ? 'Reranking requires depth of at least ' + candidatePool(k, rerank) + '.' :
        'Depth must be at least Top k. Increase depth or reduce Top k.')
      const field = event.currentTarget.querySelector<HTMLInputElement>('[name=depth]')!
      field.closest('details')!.open = true
      field.focus()
      return
    }
    const mmrPool = form.get('mmrPool') ? Number(form.get('mmrPool')) : null
    if (mmrPool !== null && mmrPool <= k) {
      reject('The MMR pool must be larger than Top k. Leave it blank to reorder packing only.')
      const field = event.currentTarget.querySelector<HTMLInputElement>('[name=mmrPool]')!
      field.closest('details')!.open = true
      field.focus()
      return
    }
    await execute({
      bundle_alias: corpus.bundle_alias, query, mode,
      dense_backend: mode === 'lexical' ? null : explore ? 'qdrant-exact' : engine,
      component_depth: mode === 'hybrid' ? depth : null,
      rrf_constant: mode === 'hybrid' ? (explore ? limits.defaultRrf : Number(form.get('constant'))) : null,
      document_ids: paper ? [String(paper)] : null,
      expansion: explore ? (corpus.rewrite_available ? 'flat' : 'parent') : form.get('expansion') as Run['config']['expansion'],
      mmr_relevance: form.get('mmrRelevance') === 'cross_encoder' ? 'cross_encoder' : 'cosine',
      mmr_pool: mmrPool, mmr_lambda: mmr ? Number(mmr) : null,
      k, rerank, context_tokens: explore ? limits.defaultContext : Number(form.get('budget')),
      generate: explore && !!corpus.rewrite_available, rewrite,
    })
  }

  const toggle = <div className="rewrite">
    <label><input type="checkbox" checked={rewrite} disabled={!corpus.rewrite_available}
      aria-describedby="rewrite-info" onChange={e => setConsent(e.target.checked)} />Query rewriting</label>
    <p className="hint" id="rewrite-info">{corpus.rewrite_available
      ? 'Rewriting sends only your question to Gemini for searches in this view and collection. Keep sensitive information off the free tier.'
      : 'Gemini is unavailable. Searches stay local.'}</p>
  </div>
  const action = <button className="run-search" type="submit">
    {pending ? (explore && corpus.rewrite_available ? 'Answering…' : 'Searching…') : explore ? 'Search' : hasRun ? 'Run again' : 'Run search'}<Icon name="arrow" />
  </button>
  return <>
    <form className="search" onSubmit={submit} onChange={onEdit}>
      <div className="query">
        {!explore && <Icon name="search" />}
        <input type="search" name="query" defaultValue={initial?.config.query} ref={input} required
          aria-label="Query" placeholder="Search for a term or ask a question…" />
        {!explore && action}
      </div>
      <div className="filters">
        <label className="filter" title={coverage(corpus, explore)}>
          <Icon name="folder" />
          <select aria-label="Collection" aria-describedby="coverage" value={corpus.bundle_alias} onChange={e => select(e.target.value)}>
            {catalog.map(b => <option key={b.bundle_alias} value={b.bundle_alias}>{b.name ?? datasetNames.get(b.dataset_id) ?? b.bundle_alias}</option>)}
          </select><Icon name="down" />
        </label>
        {corpus.papers.length > 0 && <label className="filter">
          <Icon name="file" />
          <select aria-label="Paper" name="paper" defaultValue={initial?.config.document_ids?.[0]}>
            <option value="">All papers</option>
            {corpus.papers.map(p => <option key={p.id} value={p.id}>{paperTitle(p.id, p.title)}</option>)}
          </select><Icon name="down" />
        </label>}
        {explore ? action : <label className="filter">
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
          {hasRun && <p className="hint" id="coverage">{coverage(corpus, explore)}</p>}
          <p className="hint">{corpus.modes.length === 1 ? 'Dense and hybrid search require a verified Qdrant build.' :
            { lexical: 'BM25 ranks matches to your search terms.', dense: 'The selected encoder ranks passages by cosine similarity.',
              hybrid: 'Combine lexical and dense ranks. Depth must be at least Top k.' }[mode]}</p>
          {mode !== 'lexical' && !unavailable && <label>Dense backend<select name="engine" value={engine}
            onChange={e => setEngine(e.target.value as Engine)}>
            {corpus.dense_backends.map(b => <option value={b} key={b}>{engines[b]}</option>)}
          </select></label>}
          {mode === 'hybrid' && <div className="limits">
            <label>Depth<input name="depth" type="number" min="1" max={limits.depth} required defaultValue="20" /></label>
            <label>RRF constant<input name="constant" type="number" min="1" max={limits.rrf} required defaultValue={limits.defaultRrf} /></label>
          </div>}
          <label>Evidence expansion<select name="expansion" defaultValue={initial?.config.expansion ?? 'flat'}>
            <option value="flat">Matches only</option>
            <option value="neighbors">Adjacent passages</option>
            <option value="parent">Parent with fallback</option>
          </select></label>
          {(corpus.modes.includes('dense') || mmr) && <label>MMR weight (optional)
            <input name="mmr" type="number" value={mmr} onChange={e => setMmr(e.target.value)} min="0" max="1" step="any" placeholder="Off · 0 to 1" />
          </label>}
          <label>Reranking<select name="rerank" value={rerank ? 'on' : 'off'}
            onChange={e => setRerank(e.target.value === 'on')}>
            <option value="off">Off</option>
            <option value="on">MiniLM cross-encoder</option>
          </select></label>
          {mode === 'hybrid' && rerank && mmr && <div>
            <label>MMR pool (optional)
              <input name="mmrPool" type="number" min="2" max={limits.rerankPool} placeholder="Top k"
                value={poolSize} onChange={e => setPoolSize(e.target.value)} />
            </label>
            <p className="hint">Enter 10 to let MMR choose from the first 10 reranked passages. Leave blank to reorder packing only.</p>
            {poolSize && <label>MMR relevance
              <select name="mmrRelevance" defaultValue="cosine">
                <option value="cosine">Query cosine similarity</option>
                <option value="cross_encoder">Cross-encoder score</option>
              </select>
            </label>}
          </div>}
          <div>
            <div className="limits">
              <label>Top k<input name="k" type="number" min="1" max={limits.topK} required defaultValue="5" /></label>
              <label>Token budget<input name="budget" type="number" min={limits.minContext} max={limits.maxContext} required defaultValue={limits.defaultContext} /></label>
            </div>
            <p className="hint">Top k limits the ranking. The budget limits what fits in context.</p>
          </div>
          {toggle}
        </div>
      </details>}
    </form>
    {!explore && corpus.vector_error && <p className="hint">Lexical search only. {vectorMessages[corpus.vector_error]}</p>}
    {(explore || !hasRun) && <p className="hint" id="coverage">{coverage(corpus, explore)}
      {explore && corpus.rewrite_available && <span className="sharing">Gemini receives your question and selected passages{corpus.bundle_alias.startsWith('u_') ? ' from this private collection' : ''}. The PDF stays local.</span>}
    </p>}
  </>
}
