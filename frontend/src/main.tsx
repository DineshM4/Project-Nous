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
      <p>Lab compares passage IDs from the last two successful runs on the same build. Change one setting at a time.</p>
      <h3>1. Find the passage</h3>
      <p>In Synthetic papers, use lexical search for “training inference plain text passages” with Top k 5 and 1,024 tokens.
        Find Alpha’s passage length at rank 3. Check the PDF.</p>
      <h3>2. Locate the cutoff</h3>
      <p>Lower Top k to 2. Alpha’s passage drops out before packing. For a closer look with fixture vectors,
        compare Hybrid RRF at k 5 and k 2. Open Run details to see the passage in both candidate lists.</p>
      <h3>3. Check the budget</h3>
      <p>Return to lexical at k 5. With the pinned tokenizer, lower only the budget to 83. Rank 3 stays in the list but its core no longer fits.
        Compare Previous run and Supplied evidence.</p>
      <h3>4. Check the claim</h3>
      <p>Alpha retrieves passages of 100 words. A claim that Alpha retrieves 100 passages could cite the right block
        and still get the fact wrong.</p>
      <p>Use Run details for a redacted export. Keep full exports private.</p>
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
