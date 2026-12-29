import type { Hit, Run } from '../api/search'
import { Answer, Evidence } from './Evidence'
import { membership, type Decision } from './labels'
import { Budget, candidateOutcomes, RewriteDetails, Summary } from './RunDetails'
import { Source } from './Source'

function Passage({ hit, trace, previous, comparing, branches, before, block }: {
  block: number
  branches: Run['branches']
  before?: number
  hit: Hit; trace: Decision; previous?: Decision; comparing: boolean
}) {
  const title = typeof hit.attribution === 'string' ? hit.title : hit.attribution.title
  const selected = !!trace.evidence_id
  return <li className="hit" data-passage-id={hit.passage_id}>
    <div className="hit-head">
      <strong>#{hit.rank}</strong>
      <h3>{title ?? hit.document_id}</h3>
      <span className={selected ? 'selected' : 'omitted'}>{membership(trace)}</span>
    </div>
    <div className="excerpt">
      <p>{hit.locator.kind === 'dataset_record' && hit.title && hit.text.startsWith(hit.title + '\n')
        ? hit.text.slice(hit.title.length).trimStart() : hit.text}</p>
    </div>
    <Source hit={hit}>
      <code title={'Score ' + hit.score}>{before ? 'From #' + before + ' · Logit' : 'Score'} {Number(hit.score.toPrecision(6))}</code>
      {branches.lexical && branches.dense && <div className="components">
        {Object.entries(branches).map(([name, list]) => {
          const row = list.find(candidate => candidate.passage_id === hit.passage_id)
          return <small key={name}>{name === 'dense' ? 'Cosine' : 'BM25'} {row
            ? '#' + row.rank + ' · ' + Number(row.score.toPrecision(5)) + (row.contribution ? ' · RRF +' + row.contribution.toFixed(6) : '')
            : 'outside candidate list · RRF +0'}</small>
        })}
      </div>}
      {comparing && <p className="delta">{previous
        ? (previous.rank === hit.rank ? 'Rank unchanged' : 'Rank ' + previous.rank + ' → ' + hit.rank)
          + ' · ' + (membership(previous) === membership(trace) ? 'Selection unchanged' :
            membership(previous) + ' → ' + membership(trace))
        : 'New in ranking'}</p>}
      {trace.attempts.map(a => <p className="reason" key={a.proposal}>
        {a.proposal === 'core' ? 'Packing · core' : a.proposal} · {a.reason.replaceAll('_', ' ')}
        {a.tokens_before !== null && ' · ' + a.tokens_before + ' tokens before'}
        {a.trial_tokens !== null && ' · ' + a.trial_tokens + ' tokens if added'}
      </p>)}
      {trace.duplicate_of && <small>Same text as {trace.duplicate_of}</small>}
      {trace.evidence_id && <small>Supplied in block [{block}] · Evidence {trace.evidence_id}</small>}
    </Source>
  </li>
}

export function ExploreResult({ run, inspect }: { run: Run; inspect: (run: Run) => void }) {
  return <>
    <div className="results-title"><h2>Evidence</h2>
      <button className="save-run" onClick={() => inspect(run)}>Inspect in Lab →</button></div>
    <p className="run-query">“{run.config.query}”</p>
    <p className="run-meta">{run.results.length} matches · {run.context.evidence.length} evidence blocks · {
      run.context.used_tokens ?? 'unknown'} / {run.context.cap_tokens} tokens</p>
    {run.rewrite.requested && <details>
      <summary>{run.rewrite.reason ? 'Rewrite unavailable · original used' : 'Gemini query details'}</summary>
      <RewriteDetails run={run} />
    </details>}
    <Answer run={run} />
    {run.context.evidence.length ? <section className="evidence"><Evidence run={run} /></section>
      : <p className="notice">{!run.results.length ? 'No matching passages. Try another question or filter.' :
        run.context.status === 'counter_unavailable' ? 'Ranking only. Install the pinned MiniLM tokenizer to assemble evidence.' :
        'No passage fits the budget. Inspect in Lab to adjust it.'}</p>}
  </>
}

export function Ranking({ run, previous }: { run: Run; previous?: Run }) {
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
      <p className="hint">Same build only. Lab matches passage IDs across the last two successful runs.
        Changing collections or rebuilding with a new digest clears the comparison.</p>
      <p>Changed settings · {Object.entries(run.config)
        .filter(([key, value]) => JSON.stringify(previous.config[key as keyof Run['config']]) !== JSON.stringify(value))
        .map(([key]) => key.replaceAll('_', ' ')).join(', ') || 'None'}</p>
      <Summary run={previous} outcomes={candidateOutcomes(previous)} />
      <ol>{previous.results.map((h, i) =>
        <li key={i}>{membership(previous.context.decisions[i])} · {h.document_id}<small>{h.passage_id}</small></li>)}</ol>
    </details>}
    <Summary run={run} outcomes={outcomes} />
    {dropped.length > 0 && <details className="dropped">
      <summary>{dropped.length} left the ranking</summary>
      {dropped.map(d => <div key={d.rank}>
        <p className="hint">Previously #{d.rank} · {membership(d)} → {outcomes.get(d.passage_id) ?? 'Absent from current candidate lists'}</p>
        <p>{previous?.results[d.rank - 1].text}</p>
        <small>{d.passage_id}</small>
      </div>)}
    </details>}
    {!run.results.length ? <p className="notice">No matching passages. Try different terms or a wider scope.</p> :
      run.context.used_tokens !== null && !run.context.supplied_ids.length && <p className="notice">No passages selected. Increase the token budget to fit a passage.</p>}
    <Answer run={run} />
    {run.context.evidence.length > 0 && <details className="evidence" open={!!run.answer?.claims.length}>
      <summary>Supplied evidence<span> · {run.context.evidence.length} blocks · {run.config.expansion}</span></summary>
      <p className="hint">Selected passages can share a block. Bracketed numbers identify blocks in this run.
        A claim can cite a block only if it was supplied.</p>
      <Evidence run={run} />
    </details>}
    <ol className="hits">{run.results.map((hit, i) =>
      <Passage key={hit.rank} branches={run.branches} hit={hit} trace={run.context.decisions[i]}
        block={run.context.evidence.findIndex(e => e.id === run.context.decisions[i].evidence_id) + 1}
        before={run.reranker?.movements.find(m => m.passage_id === hit.passage_id)?.before_rank}
        previous={old.get(hit.passage_id)} comparing={!!previous} />)}</ol>
  </>
}
