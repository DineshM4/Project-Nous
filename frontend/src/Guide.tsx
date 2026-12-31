import { useRef, type ReactNode } from 'react'
import { Icon } from './Icon'

export type View = 'Library' | 'Explore' | 'Lab'

const steps: Record<View, [string, ReactNode][]> = {
  Library: [
    ['Choose a collection', <>Select a collection to see its papers. If it’s marked <strong>Ready</strong>, choose <strong>Explore collection</strong> to start searching.</>],
    ['Create your own', <>Built-in collections are read-only. Choose <strong>New collection</strong>, enter a name and select <strong>Create collection</strong>.</>],
    ['Add papers', <>Choose <strong>Import paper</strong> to upload a PDF with selectable text or paste an arXiv link. You can add several papers before indexing.</>],
    ['Make them searchable', <>Select <strong>Build index</strong> and wait for <strong>Ready</strong>. Build again after adding or removing papers.</>],
  ],
  Explore: [
    ['Choose where to search', <>Pick a collection. Keep <strong>All papers</strong> to search the whole collection, or select one title to narrow the search.</>],
    ['Ask a question', <>Type a question and select <strong>Search</strong>, or choose an example to run it immediately. If Gemini can’t answer, check the matching passages.</>],
    ['Check the source', <>Select a numbered citation or a page link to open the original PDF alongside the result. Check the highlighted text in context. Science abstracts have no PDF.</>],
    ['Follow up', <>If one paper lacks evidence, try <strong>Search all papers</strong>. Choose <strong>Inspect in Lab</strong> to see how Nous ranked the matches.</>],
  ],
  Lab: [
    ['Choose a search method', <>Pick a collection and a paper filter. Lexical matches words, dense finds similar meanings, and hybrid combines both when available.</>],
    ['Run a search', <>Enter a question and choose <strong>Run search</strong>. Open a page link to check a match or <strong>Source details</strong> to see why it was included or skipped.</>],
    ['Adjust one setting', <>Open Settings. <strong>Top k</strong> limits the number of matches. <strong>Token budget</strong> limits how much text can go into the answer.</>],
    ['Compare two runs', <>Select <strong>Run again</strong>. Open <strong>Previous run</strong> to compare the last two searches on the same build. <strong>Supplied evidence</strong> shows which passages fit.</>],
  ],
}

export function Guide({ view }: { view: View }) {
  const dialog = useRef<HTMLDialogElement>(null)
  return <>
    <button className="guide" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>
      <Icon name="book" />{view} guide
    </button>
    <dialog className="guide-panel" ref={dialog} aria-labelledby="guide-title"
      onClick={event => { if (event.target === event.currentTarget) event.currentTarget.close() }}>
      <div className="guide-heading">
        <h2 id="guide-title"><Icon name="book" />{view} guide</h2>
        <button aria-label="Close guide" onClick={() => dialog.current?.close()}>×</button>
      </div>
      <div className="guide-content">
        <ol>{steps[view].map(([title, body]) =>
          <li key={title}><h3>{title}</h3><p>{body}</p></li>
        )}</ol>
        {view === 'Lab' && <details>
          <summary>Try a budget comparison with Demo papers</summary>
          <p>Choose Demo papers, All papers and Lexical · BM25. Set Top k to 5, expansion to Matches only and the budget to 1,024 tokens.
            Search for “training inference plain text passages” and open the PDF at rank 3.</p>
          <p>Lower the budget to 160 and run again. Two passages fit. At 83 tokens, only one fits.
            Check Source details at rank 3, then restore 1,024 tokens and lower Top k to 2. The third match now drops out before the budget check.</p>
          <p>Alpha and Beta are fictional methods. Alpha retrieves passages of 100 words. Check the units before concluding it retrieves 100 passages.</p>
          <p>Open Run details for a redacted export. Keep full exports private.</p>
        </details>}
      </div>
    </dialog>
  </>
}
