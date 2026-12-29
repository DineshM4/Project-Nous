import { useEffect, useRef, useState } from 'react'
import type { Bundle, Run } from '../api/search'
import { Examples, SearchForm } from './SearchForm'
import { ExploreResult, Ranking } from './SearchResults'
import { useCatalog } from './useCatalog'
import { useSearch } from './useSearch'

type Workspace = {
  onRewrite: (enabled: boolean) => void
  explore: boolean; initial?: Run; inspect: (run: Run) => void
}

function Inspector({ catalog, corpus, select, refresh, explore, initial, inspect, onRewrite }: Workspace & {
  catalog: Bundle[]; corpus: Bundle; select: (alias: string) => void; refresh: () => void
}) {
  const input = useRef<HTMLInputElement>(null)
  const results = useRef<HTMLElement>(null)
  const { runs, draft, pending, error, execute, edit, resetRequest, setError } = useSearch(corpus, initial, refresh, () => {
    if (document.activeElement?.closest('.examples')) results.current?.focus({ preventScroll: true })
  })

  useEffect(() => {
    if (runs.length && window.matchMedia('(max-width: 760px)').matches) {
      results.current?.focus({ preventScroll: true })
      results.current?.scrollIntoView({ block: 'start' })
    }
  }, [runs])

  useEffect(() => {
    if (error) results.current?.querySelector('[role=alert]')?.scrollIntoView({ block: 'nearest' })
  }, [error])

  function choose(query: string) {
    const field = input.current!
    field.value = query
    field.form!.requestSubmit()
  }

  return <>
    <SearchForm catalog={catalog} corpus={corpus} select={select} explore={explore} initial={initial}
      onRewrite={onRewrite} input={input} hasRun={runs.length > 0} pending={pending}
      onEdit={edit} resetRequest={resetRequest} setError={setError} execute={execute} />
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
  const [seed, clearSeed] = useState(initial)
  const { catalog, corpus, refresh, error } = useCatalog(alias, select)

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
