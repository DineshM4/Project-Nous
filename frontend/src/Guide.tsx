import { useRef, type ReactNode } from 'react'
import { mmrLabel, modeHelp, modeNames } from './search/labels'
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
    ['Choose what to search', <>Pick a collection. Keep <strong>All papers</strong> or choose one title, then select a search method. Open <strong>Lab glossary</strong> for help with search methods and settings.</>],
    ['Run a search', <>Enter a question and select <strong>Run search</strong>. Open <strong>Match details</strong> on a result to see why it was selected or skipped. Follow its page link to check the original PDF.</>],
    ['Adjust one setting', <>Open <strong>Evidence for AI</strong> to see what fits. In <strong>Settings</strong>, lower the <strong>Token budget</strong> to allow less text. Keep <strong>Top k</strong>, the maximum number of matches, unchanged.</>],
    ['Compare two runs', <>Select <strong>Run again</strong>. Compare the budget bars, then open <strong>Previous run</strong> to see which passages changed. Expand <strong>Search diagnostics</strong> to check settings or export results.</>],
  ],
}

function LabGlossary() {
  return <>
    <h3>Search methods</h3>
    <dl>
      <dt>{modeNames.lexical}</dt><dd>{modeHelp.lexical}</dd>
      <dt>{modeNames.dense}</dt><dd>{modeHelp.dense}</dd>
      <dt>{modeNames.hybrid}</dt><dd>{modeHelp.hybrid}</dd>
    </dl>
    <h3>Reading results</h3>
    <dl>
      <dt>Search diagnostics</dt>
      <dd>See which settings were used, how passages ranked and how long the search took.</dd>
      <dt>Evidence for AI</dt>
      <dd>See which passages and surrounding text fit the token budget for an AI answer.</dd>
      <dt>Match details</dt>
      <dd>Read the full passage and see why it was selected or skipped.</dd>
    </dl>
    <details>
      <summary>Search settings</summary>
      <h3>Question and evidence</h3>
      <dl>
        <dt>Query rewriting</dt>
        <dd>When enabled, Nous sends only your question to Gemini to rephrase it before searching your papers locally.</dd>
        <dt>Top k</dt>
        <dd>Limits the final list to the best matches, so a value of 5 shows up to five passages.</dd>
        <dt>Token budget</dt>
        <dd>Limits how much evidence fits in an AI request, measured in tokens (words or parts of words).</dd>
        <dt>Evidence expansion</dt>
        <dd>Choose whether to keep just the matches, add neighboring passages or try the larger passage they came from if space allows.</dd>
      </dl>
      <h3>Semantic and hybrid search</h3>
      <dl>
        <dt>Semantic search backend</dt>
        <dd>Qdrant exact checks every eligible passage, while Qdrant approximate can run faster but may miss a close match.</dd>
        <dt>Depth</dt>
        <dd>In hybrid search, a depth of 20 considers up to 20 keyword matches and 20 semantic matches before combining the lists.</dd>
        <dt>RRF constant</dt>
        <dd>In hybrid search, lower values favor top ranks, while higher values give more weight to appearing in both lists.</dd>
      </dl>
      <h3>Ranking and variety</h3>
      <dl>
        <dt>Reranking</dt>
        <dd>MiniLM reads your question alongside each candidate passage to put the most relevant matches first.</dd>
        <dt>{mmrLabel}</dt>
        <dd>Set a value near 1 to favor close matches, near 0 to favor passages that add new information, or leave it blank to disable MMR.</dd>
        <dt>MMR pool</dt>
        <dd>In hybrid search with reranking and MMR on, enter a number larger than Top k to let MMR choose from more matches.</dd>
        <dt>MMR relevance</dt>
        <dd>With a pool set, choose whether MMR judges relevance by similarity to your question or by the MiniLM reranking score.</dd>
      </dl>
    </details>
    <details>
      <summary>Advanced terms</summary>
      <dl>
        <dt>Reciprocal rank fusion (RRF)</dt>
        <dd>Hybrid search gives a passage points for each list it appears in, with more points for higher ranks.</dd>
        <dt>Cross-encoder reranking</dt>
        <dd>A model reads your question and each passage together to reorder the matches by relevance.</dd>
        <dt>Maximal marginal relevance (MMR)</dt>
        <dd>MMR favors relevant passages that add information beyond what’s already been selected.</dd>
      </dl>
    </details>
  </>
}

function HelpDialog({ view, kind, children }: { view: View; kind: 'guide' | 'glossary'; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const title = <><Icon name={kind === 'guide' ? 'book' : 'dictionary'} />{view} {kind}</>
  return <>
    <button className="guide" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>
      {title}
    </button>
    <dialog className="guide-panel" ref={dialog} aria-labelledby={kind + '-title'}
      onClick={event => { if (event.target === event.currentTarget) event.currentTarget.close() }}>
      <div className="guide-heading">
        <h2 id={kind + '-title'}>{title}</h2>
        <button aria-label={'Close ' + kind} onClick={() => dialog.current?.close()}>×</button>
      </div>
      <div className="guide-content">{children}</div>
    </dialog>
  </>
}

export function Guide({ view }: { view: View }) {
  return <div className="help-buttons">
    <HelpDialog view={view} kind="guide">
      <ol>{steps[view].map(([title, body]) =>
        <li key={title}><h3>{title}</h3><p>{body}</p></li>
      )}</ol>
      {view === 'Lab' && <details>
        <summary>Try a budget comparison with Demo papers</summary>
        <p>Choose Demo papers, All papers and {modeNames.lexical}. Set Top k to 5, expansion to Matches only and the budget to 1,024 tokens.
          Search for “training inference plain text passages” and open the PDF at rank 3.</p>
        <p>Lower the budget to 160 and run again. Two passages fit. At 83 tokens, only one fits.
          Check Match details at rank 3, then restore 1,024 tokens and lower Top k to 2. The third match now drops out before the budget check.</p>
        <p>Alpha and Beta are fictional methods. Alpha retrieves passages of 100 words. Check the units before concluding it retrieves 100 passages.</p>
        <p>Use a redacted export to share settings and timings. The full JSON export includes your question, source text, internal IDs and hashes.</p>
      </details>}
    </HelpDialog>
    {view === 'Lab' && <HelpDialog view={view} kind="glossary"><LabGlossary /></HelpDialog>}
  </div>
}
