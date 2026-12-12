import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { compare, dimensionIds, dimensions, loadPapers, type Matrix, type Paper } from './api'
import { ComparisonMatrix, paperTitle } from './ComparisonMatrix'
import { SearchLab } from './SearchLab'
import './style.css'

type Result = { kind: 'idle' | 'loading' } | { kind: 'error'; message: string } | { kind: 'ready'; matrix: Matrix }

function message(error: unknown) {
  return error instanceof Error ? error.message : 'The service could not be reached.'
}

function Comparison() {
  const [papers, setPapers] = useState<Paper[]>([])
  const [libraryError, setLibraryError] = useState('')
  const [libraryAttempt, setLibraryAttempt] = useState(0)
  const [selected, setSelected] = useState<string[]>([])
  const [result, setResult] = useState<Result>({ kind: 'idle' })
  const current = useRef<AbortController | null>(null)

  useEffect(() => {
    const request = new AbortController()
    loadPapers(request.signal).then(rows => {
      if (request.signal.aborted) return
      setPapers(rows)
      setSelected(rows.slice(0, 2).map(p => p.paper_version_id))
    }).catch(error => { if (!request.signal.aborted) setLibraryError(message(error)) })
    return () => { request.abort(); current.current?.abort() }
  }, [libraryAttempt])

  function toggle(id: string) {
    current.current?.abort()
    setResult({ kind: 'idle' })
    setSelected(ids => ids.includes(id) ? ids.filter(i => i !== id) : [...ids, id])
  }

  const selectedPapers = selected.map(id => papers.find(p => p.paper_version_id === id)!)

  async function run() {
    current.current?.abort()
    const request = new AbortController()
    current.current = request
    setResult({ kind: 'loading' })
    try {
      const matrix = await compare(selectedPapers, request.signal)
      if (!request.signal.aborted) setResult({ kind: 'ready', matrix })
    } catch (error) {
      if (!request.signal.aborted) setResult({ kind: 'error', message: message(error) })
    }
  }

  return (
    <main>
      <h1>Compare papers</h1>
      <p className="intro">Compare retrieval methods across four dimensions using synthetic research papers.</p>
      <div className="workspace">
        <section className="library" aria-labelledby="library">
          <h2 id="library">Paper library</h2><p className="hint">Select two or three papers.</p>
          {libraryError ? <div role="alert">{libraryError}<button onClick={() => {
            setLibraryError(''); setLibraryAttempt(n => n + 1)
          }}>Retry library</button></div> : papers.length === 0 ? <p role="status">Loading papers…</p> :
          <fieldset><legend className="sr-only">Papers to compare</legend>
            {papers.map(p => <label key={p.paper_version_id} className={selected.includes(p.paper_version_id) ? 'chosen' : ''}>
              <input type="checkbox" checked={selected.includes(p.paper_version_id)}
                disabled={!selected.includes(p.paper_version_id) && selected.length >= 3}
                onChange={() => toggle(p.paper_version_id)} />
              <span>{paperTitle(p)}<small>{p.paper_version_id}</small></span>
            </label>)}
          </fieldset>}
          <div className="selection-count" aria-live="polite">{selected.length} selected</div>
          <button className="compare" disabled={selected.length < 2 || result.kind === 'loading'} onClick={run}>
            {result.kind === 'loading' ? 'Comparing…' : 'Compare papers'} <span aria-hidden="true">→</span>
          </button>
        </section>
        <section className="results" aria-labelledby="results">
          <h2 id="results">Comparison matrix</h2>
          {result.kind === 'ready' ? <>
            <p className="hint" role="status">{result.matrix.paper_version_ids.length} papers · 4 dimensions. Select a claim to inspect its evidence.</p>
            <ComparisonMatrix matrix={result.matrix} papers={selectedPapers} />
          </> : result.kind === 'error' ?
            <div className="error" role="alert"><h3>Comparison unavailable</h3><p>{result.message}</p></div> :
            result.kind === 'loading' ? <p className="notice" role="status">Comparing the selected papers…</p> :
            <><p className="hint">Run a comparison to see the papers side by side.</p>
              <dl>{dimensionIds.map(dim => <div key={dim}><dt>{dimensions[dim][0]}</dt><dd>{dimensions[dim][1]}</dd></div>)}</dl>
            </>}
        </section>
      </div>
    </main>
  )
}

function App() {
  const lab = location.pathname === '/lab'
  document.title = (lab ? 'Retrieval Lab' : 'Compare papers') + ' · Project Nous'
  return <>
    <header><div className="bar"><span className="brand"><b aria-hidden="true">N</b>Project Nous</span>
      <nav aria-label="Workspace">
        <a href="/lab" aria-current={lab ? 'page' : undefined}>Retrieval Lab</a>
        <a href="/" aria-current={lab ? undefined : 'page'}>Comparison matrix</a>
      </nav>
      <span className="mode">{lab ? 'Lexical · FTS5' : 'Fixture example'}</span>
    </div></header>
    {lab ? <SearchLab /> : <Comparison />}
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
