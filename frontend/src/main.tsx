import { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { SearchLab } from './search/SearchLab'
import { PdfReader } from './PdfReader'
import { Library } from './Library'
import type { Run } from './api/search'
import { Icon } from './Icon'
import './style.css'

type View = 'Library' | 'Explore' | 'Lab'

function Header({ view, go, gemini }: { view: View; gemini: boolean; go: (view: View) => void }) {
  const guide = useRef<HTMLDialogElement>(null)
  return <header>
    <div className="bar">
      <span className="brand"><Icon name="layers" /><span>nous<span>.</span></span></span>
      <div className="tools">
        <span className="local" title={gemini ? (view === 'Explore' ? 'Gemini receives your question and selected passages.' : 'Gemini rewrites your question.') : undefined}>
          <Icon name="search" />{gemini ? 'Gemini on' : 'Local search'}
        </span>
        {view === 'Lab' && <button className="guide" onClick={() => guide.current?.showModal()}><Icon name="book" />Lab guide</button>}
      </div>
      <nav aria-label="Workspace">{(['Library', 'Explore', 'Lab'] as const).map(page =>
        <button key={page} aria-current={page === view ? 'page' : undefined} onClick={() => go(page)}>{page}</button>)}</nav>
    </div>
    <dialog aria-labelledby="guide" ref={guide}>
      <form method="dialog"><button aria-label="Close guide">×</button></form>
      <h2 id="guide">Compare two runs</h2>
      <p>Alpha and Beta are fictional search methods in the demo PDFs. Lab compares passage IDs from the last two successful runs on the same build. Change one setting at a time.</p>
      <h3>1. Find the passage</h3>
      <p>Choose Demo papers, All papers and Lexical · BM25. In Settings, use Top k 5, Matches only and 1,024 tokens.
        Select “training inference plain text passages” under Examples. Open the PDF at rank 3.</p>
      <h3>2. Check the budget</h3>
      <p>In Settings, lower Token budget to 160 and choose Run again. Two of five passages fit. At 83 tokens, only one fits.
        Open Source details at rank 3 to see why it was omitted. Expand Previous run to compare limits and Supplied evidence to read what fit.</p>
      <h3>3. Locate the cutoff</h3>
      <p>Restore 1,024 tokens and run again. Lower Top k to 2 and rerun. Alpha now drops out before the budget check.
        If Hybrid RRF is available, repeat at Top k 5 and 2. Open Run details to find Alpha in both candidate lists.</p>
      <h3>4. Check the claim</h3>
      <p>Alpha retrieves passages of 100 words. A claim that Alpha retrieves 100 passages could cite the right block
        and still get the fact wrong.</p>
      <p>Use Run details for a redacted export. Keep full exports private.</p>
    </dialog>
  </header>
}

function App() {
  const [view, setView] = useState<View>('Explore')
  const [gemini, setGemini] = useState(false)
  const [alias, select] = useState('papers')
  const [transfer, setTransfer] = useState<Run>()
  function go(next: View, run?: Run) {
    setTransfer(run)
    setView(next)
  }
  return <>
    <Header gemini={gemini} view={view} go={go} />
    <PdfReader key={view}>
      {view === 'Library'
        ? <Library alias={alias} select={select} explore={id => { select(id); go('Explore') }} />
        : <SearchLab onGemini={setGemini} alias={alias} select={select} explore={view === 'Explore'}
            initial={transfer} inspect={run => go('Lab', run)} library={() => go('Library')} />}
    </PdfReader>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
