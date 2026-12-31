import type { Bundle, Hit, Run } from '../api/search'
import { Answer, Evidence } from './Evidence'
import { membership, type Decision } from './labels'
import { Budget, candidateOutcomes, Summary } from './RunDetails'
import { PassageLinks, Source, titleOf } from './Source'

function selectionReason(run: Run, trace: Decision) {
  const total = trace.attempts[0].trial_tokens
  switch (trace.decision) {
    case 'over_budget':
      return 'Adding this passage would use ' + total + ' tokens, over the budget of ' + run.context.cap_tokens + '.'
    case 'duplicate': {
      const match = run.results.find(h => h.passage_id === trace.duplicate_of)
      return match ? 'Same text as match #' + match.rank + '.' : 'Duplicate of a higher-ranked match.'
    }
    case 'counter_unavailable':
      return 'Ranked only. The token counter is unavailable.'
    case 'overlap':
      return 'This text is already covered by the selected passages.'
    case 'supplied':
      return 'This passage fit the budget. The total reached ' + total + ' of ' + run.context.cap_tokens + ' tokens.'
  }
}

function Passage({ run, hit, trace, previous, comparing }: {
  run: Run; hit: Hit; trace: Decision; previous?: Decision; comparing: boolean
}) {
  const { lexical, dense } = run.branches
  const rank = (rows: typeof lexical) => rows?.find(row => row.passage_id === hit.passage_id)?.rank
  const keywordRank = rank(lexical)
  const semanticRank = rank(dense)
  const before = run.reranker?.movements.find(m => m.passage_id === hit.passage_id)?.before_rank
  const selected = !!trace.evidence_id
  return <li className="hit">
    <div className="hit-head">
      <strong>#{hit.rank}</strong>
      <h3>{titleOf(hit)}</h3>
      <span className={selected ? 'selected' : 'omitted'}>{membership(trace)}</span>
    </div>
    <div className="excerpt">
      <p>{hit.locator.kind === 'dataset_record' && hit.title && hit.text.startsWith(hit.title + '\n')
        ? hit.text.slice(hit.title.length).trimStart() : hit.text}</p>
    </div>
    <PassageLinks hit={hit} run={run} />
    <Source run={run} hit={hit}>
      <p className="reason">{selectionReason(run, trace)}</p>
      {lexical && dense && <p className="components">Keyword {keywordRank ? '#' + keywordRank : 'outside results'}
        {' · '}Semantic {semanticRank ? '#' + semanticRank : 'outside results'}</p>}
      {before && <p className="hint">Before reranking #{before} · Final rank #{hit.rank}</p>}
      {comparing && <p className="delta">{previous
        ? (previous.rank === hit.rank ? 'Rank unchanged' : 'Rank ' + previous.rank + ' → ' + hit.rank)
          + ' · ' + (membership(previous) === membership(trace) ? 'Selection unchanged' :
            membership(previous) + ' → ' + membership(trace))
        : 'New in ranking'}</p>}
      <blockquote>{hit.text}</blockquote>
    </Source>
  </li>
}

export function Ranking({ run, previous, corpus }: { run: Run; previous?: Run; corpus: Bundle }) {
  const outcomes = candidateOutcomes(run)
  const old = new Map(previous?.context.decisions.map(d => [d.passage_id, d]))
  const ids = new Set(run.results.map(h => h.passage_id))
  const dropped = previous?.context.decisions.filter(d => !ids.has(d.passage_id)) ?? []
  return <>
    <div className="results-title"><h2>Ranked passages</h2><span>Top k {run.config.k}</span></div>
    <Budget run={run} label="Current run" />
    {run.context.used_tokens === null && <p className="notice">Ranking only. Install the pinned MiniLM tokenizer to assemble evidence.</p>}
    {previous && <details className="previous">
      <summary><Budget run={previous} label="Previous run" /></summary>
      <p className="hint">Lab compares the last two searches on the same index. Switching collections or rebuilding the index clears the comparison.</p>
      <p>Changed settings · {Object.entries(run.config)
        .filter(([key, value]) => JSON.stringify(previous.config[key as keyof Run['config']]) !== JSON.stringify(value))
        .map(([key]) => key === 'document_ids' ? 'paper filter' : key.replaceAll('_', ' ')).join(', ') || 'None'}</p>
      <Summary corpus={corpus} run={previous} outcomes={candidateOutcomes(previous)} />
      <ol>{previous.results.map((h, i) =>
        <li key={i}>{membership(previous.context.decisions[i])} · {titleOf(h)}</li>)}</ol>
    </details>}
    <Summary corpus={corpus} run={run} outcomes={outcomes} />
    {dropped.length > 0 && <details className="dropped">
      <summary>{dropped.length} left the ranking</summary>
      {dropped.map(d => <div key={d.rank}>
        <p className="hint">Previously #{d.rank} · {membership(d)} → {outcomes.get(d.passage_id) ?? 'Absent from current candidate lists'}</p>
        <p>{previous?.results[d.rank - 1].text}</p>
      </div>)}
    </details>}
    {!run.results.length ? <p className="notice">No matching passages. Try different terms or a wider scope.</p> :
      run.context.used_tokens !== null && !run.context.supplied_ids.length && <p className="notice">No passages selected. Increase the token budget to fit a passage.</p>}
    <Answer run={run} />
    {run.context.evidence.length > 0 && <details className="evidence" open={!!run.answer?.claims.length}>
      <summary>Evidence for AI<span> · {run.context.evidence.length} blocks · {run.config.expansion}</span></summary>
      <p className="hint">These passages fit the token budget.{run.answer?.claims.length
        ? ' The numbers match the citations in the answer.' : ''}</p>
      <Evidence run={run} />
    </details>}
    <ol className="hits">{run.results.map((hit, i) =>
      <Passage run={run} key={hit.rank} hit={hit} trace={run.context.decisions[i]}
        previous={old.get(hit.passage_id)} comparing={!!previous} />)}</ol>
  </>
}
