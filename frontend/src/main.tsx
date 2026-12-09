import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { compare, dimensionIds, dimensions, loadPapers, type Matrix, type Paper } from './api'
import './style.css'

type Result = { kind: 'idle' | 'loading' } | { kind: 'error'; message: string } | { kind: 'ready'; matrix: Matrix }

function message(error: unknown) {
  return error instanceof Error ? error.message : 'The service could not be reached.'
}

function title(paper: Paper) {
  return paper.title.replace(/ \(synthetic fixture, v1\)$/, '')
}

function MatrixTable({ matrix, papers }: { matrix: Matrix; papers: Paper[] }) {
  return <div className="table-scroll" role="region" aria-label="Comparison matrix" tabIndex={0}>
    <table>
      <caption className="sr-only">Retrieval methods by dimension and selected paper</caption>
      <thead><tr><th scope="col">Dimension</th>{papers.map(p =>
        <th scope="col" key={p.paper_version_id}>{title(p)}</th>)}</tr></thead>
      <tbody>{dimensionIds.map(dim => <tr key={dim}>
        <th scope="row">{dimensions[dim][0]}</th>
        {papers.map(p => {
          const cell = matrix.cells.find(c => c.dimension_id === dim && c.paper_version_id === p.paper_version_id)!
          return <td key={p.paper_version_id}>{cell.status === 'supported' ? cell.claim :
            <><strong className="missing">Insufficient evidence</strong>{cell.reason}</>}</td>
        })}
      </tr>)}</tbody>
    </table>
  </div>
}

function App() {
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

  async function run() {
    current.current?.abort()
    const request = new AbortController()
    current.current = request
    setResult({ kind: 'loading' })
    try {
      const matrix = await compare(selected, request.signal)
      if (!request.signal.aborted) setResult({ kind: 'ready', matrix })
    } catch (error) {
      if (!request.signal.aborted) setResult({ kind: 'error', message: message(error) })
    }
  }

  return <>
    <header><div className="bar"><span className="brand"><b aria-hidden="true">N</b>Project Nous</span>
      <span className="mode">Fixture example</span></div></header>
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
              <span>{title(p)}<small>{p.paper_version_id}</small></span>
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
            <p className="hint" role="status">{result.matrix.paper_version_ids.length} papers · 4 dimensions</p>
            <MatrixTable matrix={result.matrix} papers={selected.map(id => papers.find(p => p.paper_version_id === id)!)} />
          </> : result.kind === 'error' ?
            <div className="error" role="alert"><h3>Comparison unavailable</h3><p>{result.message}</p></div> :
            result.kind === 'loading' ? <p className="notice" role="status">Comparing the selected papers…</p> :
            <><p className="hint">Run a comparison to see the papers side by side.</p>
              <dl>{dimensionIds.map(dim => <div key={dim}><dt>{dimensions[dim][0]}</dt><dd>{dimensions[dim][1]}</dd></div>)}</dl>
            </>}
        </section>
      </div>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
