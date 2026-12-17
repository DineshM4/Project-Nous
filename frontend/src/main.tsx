import { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { SearchLab } from './SearchLab'
import { Library } from './Library'
import type { Run } from './searchApi'
import './style.css'

type View = 'Library' | 'Explore' | 'Lab'

function Header({ view, go }: { view: View; go: (view: View) => void }) {
  const guide = useRef<HTMLDialogElement>(null)
  return <header>
    <div className="bar">
      <span className="brand">
        <svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">
          <rect width="36" height="36" rx="9" fill="currentColor" />
          <path d="M8 23l10 5 10-5M8 18l10 5 10-5M8 13l10 5 10-5-10-5z"
            fill="none" stroke="#f7f9ec" strokeWidth="1.8" strokeLinejoin="round" strokeLinecap="round" />
        </svg>Project Nous
      </span>
      <span className="local">Local search</span>
      <button className="guide" onClick={() => guide.current?.showModal()}>
        <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden="true">
          <path d="M10 5Q6 2 1.5 4v12Q6 14 10 17q4-3 8.5-1V4Q14 2 10 5v12" fill="none" stroke="currentColor" strokeWidth="1.4"/>
        </svg>Lab guide
      </button>
      <nav aria-label="Workspace">{(['Library', 'Explore', 'Lab'] as const).map(page =>
        <button key={page} aria-current={page === view ? 'page' : undefined} onClick={() => go(page)}>{page}</button>)}</nav>
    </div>
    <dialog aria-labelledby="guide" ref={guide}>
      <form method="dialog"><button aria-label="Close guide">×</button></form>
      <h2 id="guide">Compare two runs</h2>
      <h3>1. Rank passages</h3>
      <p>Try an example query. Lexical search uses BM25 to rank matching terms. Dense search uses cosine similarity to find related meanings. Hybrid RRF combines the two lists by rank.</p>
      <h3>2. Change one setting</h3>
      <p>Lower the token budget and run again. Ranks stay fixed while the supplied evidence can change. A paper filter changes which passages can compete in the first place.</p>
      <h3>3. Check the evidence</h3>
      <p>Review movement since the previous run, then inspect a source page or record. Run details include timings and a redacted JSON export. Full exports include your question and paper text. Keep them private.</p>
    </dialog>
  </header>
}

function App() {
  const [view, setView] = useState<View>('Lab')
  const [alias, select] = useState('')
  const [transfer, setTransfer] = useState<Run>()
  function go(next: View, run?: Run) {
    setTransfer(run)
    setView(next)
  }
  return <>
    <Header view={view} go={go} />
    {view === 'Library'
      ? <Library alias={alias} select={select} explore={id => { select(id); go('Explore') }} />
      : <SearchLab key={view} alias={alias} select={select} explore={view === 'Explore'}
          initial={transfer} inspect={run => go('Lab', run)} library={() => go('Library')} />}
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
