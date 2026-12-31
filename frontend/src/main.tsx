import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { SearchLab } from './search/SearchLab'
import { PdfReader } from './PdfReader'
import { Library } from './Library'
import type { Run } from './api/search'
import { Icon } from './Icon'
import { Guide, type View } from './Guide'
import './style.css'

function Header({ view, go }: { view: View; go: (view: View) => void }) {
  return <header>
    <div className="bar">
      <span className="brand"><Icon name="layers" /><span>nous<span>.</span></span></span>
      <Guide key={view} view={view} />
      <nav aria-label="Workspace">{(['Library', 'Explore', 'Lab'] as const).map(page =>
        <button key={page} aria-current={page === view ? 'page' : undefined} onClick={() => go(page)}>{page}</button>)}</nav>
    </div>
  </header>
}

function App() {
  const [view, setView] = useState<View>('Explore')
  const [alias, select] = useState('papers')
  const [transfer, setTransfer] = useState<Run>()
  function go(next: View, run?: Run) {
    setTransfer(run)
    setView(next)
  }
  return <>
    <Header view={view} go={go} />
    <PdfReader key={view}>
      {view === 'Library'
        ? <Library alias={alias} select={select} explore={id => { select(id); go('Explore') }} />
        : <SearchLab alias={alias} select={select} explore={view === 'Explore'}
            initial={transfer} inspect={run => go('Lab', run)} library={() => go('Library')} />}
    </PdfReader>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
