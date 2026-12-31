import { useEffect, useRef, useState } from 'react'
import type { Bundle, Run } from '../api/search'
import { useResetReader } from '../PdfReader'
import { Examples, SearchForm } from './SearchForm'
import { ExploreResult } from './ExploreResult'
import { Ranking } from './SearchResults'
import { useCatalog } from './useCatalog'
import { useSearch } from './useSearch'

type Workspace = {
  explore: boolean; initial?: Run; inspect: (run: Run) => void
}

function Inspector({ catalog, corpus, select, refresh, explore, initial, inspect }: Workspace & {
  catalog: Bundle[]; corpus: Bundle; select: (alias: string) => void; refresh: () => void
}) {
  const [paper, setPaper] = useState(initial?.config.document_ids?.[0] ?? '')
  const input = useRef<HTMLInputElement>(null)
  const results = useRef<HTMLElement>(null)
  const { runs, draft, pending, error, execute, edit, reject } = useSearch(corpus, initial, refresh, () => {
    if (document.activeElement?.closest('.examples')) results.current?.focus({ preventScroll: true })
  })

  useResetReader(runs[0]?.request_id)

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
    <SearchForm paper={paper} setPaper={setPaper} catalog={catalog} corpus={corpus} select={select} explore={explore} initial={initial}
      input={input} hasRun={runs.length > 0} pending={pending}
      onEdit={edit} reject={reject} execute={execute} />
    <section className="results" aria-label="Search results" tabIndex={-1} ref={results}>
      {error && <div className="error" role="alert">{error}{runs.length > 0 && ' Showing the last successful run.'}</div>}
      <div role="status" className="sr-only">{pending ? 'Searching…' : runs.length ?
        explore ? runs[0].results.length + ' matches' : runs[0].results.length + ' ranked, ' + runs[0].context.supplied_ids.length + ' selected' : ''}</div>
      {draft && runs.length > 0 && <p className="hint">Showing the last completed search for “{runs[0].config.query}”. Submit to apply your changes.</p>}
      {runs.length > 0 && (explore ? <ExploreResult run={runs[0]} inspect={inspect}
        canSearchAll={!!paper && !draft && !pending && !error} /> :
        <Ranking corpus={corpus} key={runs[0].request_id} run={runs[0]} previous={runs[1]} />)}
      {!explore && corpus.rewrite_available && !draft && runs[0]?.context.evidence.length > 0 && !runs[0].answer && <div className="notice">
        <p>Want a summary from Gemini?</p>
        <p className="hint">This repeats your search and sends your question and selected passages to Google, including private text. Your PDF stays local.</p>
        <button className="save-run" disabled={pending} onClick={() =>
          execute({ ...runs[0].config, generate: true }, runs[0].rewrite.requested ? runs[0].rewrite : undefined)}>
          Send to Google and answer
        </button>
      </div>}
      {!runs.length && <Examples paper={paper} explore={explore} corpus={corpus} choose={choose} />}
    </section>
  </>
}

export function SearchLab({ alias, select, explore, initial, inspect, library }: Workspace & {
  alias: string; select: (alias: string) => void; library: () => void
}) {
  const [seed, clearSeed] = useState(initial)
  const { catalog, corpus, refresh, error } = useCatalog(alias, select)

  useEffect(() => { if (catalog.length) clearSeed(undefined) }, [catalog])

  return <main className={explore ? 'explore' : 'lab'}>
    <h1>{explore ? 'Explore' : 'Retrieval Lab'}</h1>
    <p className="intro">{explore ? 'Ask a question and check the answer against the original paper.' :
      'Compare rankings and see which passages fit the token budget.'}</p>
    {error ? <div className="error" role="alert">Search unavailable. {error} <button onClick={refresh}>Retry</button> · <button onClick={library}>Open Library</button></div>
      : corpus ? <Inspector key={corpus.bundle_alias + '/' + corpus.bundle_id}
          initial={seed?.bundle_id === corpus.bundle_id && seed.config.bundle_alias === alias ? seed : undefined}
          explore={explore} inspect={inspect} catalog={catalog} corpus={corpus} select={select} refresh={refresh} />
        : <p role="status">Loading collections…</p>}
  </main>
}
