import type { Run } from '../api/search'
import { datasetNames } from '../collectionNames'
import { engines, membership, modeNames } from './labels'

function saveRun(run: Run, full = false) {
  const { request_id, bundle_id, timings_ms, retrieval_ms, packing_ms, context, config } = run
  const { query: _query, document_ids: _documents, ...settings } = config
  const output = full ? run : { request_id, bundle_id, timings_ms, retrieval_ms, packing_ms, settings,
    ranked: run.results.length, selected: context.supplied_ids.length, tokens: context.used_tokens }
  const link = document.createElement('a')
  link.download = 'nous-' + run.request_id + '.json'
  link.href = URL.createObjectURL(new Blob([JSON.stringify(output)], { type: 'application/json' }))
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

// Follow the recorded IDs. Branch rank alone cannot establish a fused rank.
export function candidateOutcomes(run: Run) {
  const outcomes = new Map<string, string>()
  if (run.config.mode === 'hybrid') {
    const excluded = run.reranker ? 'Outside the reranking pool after fusion' : 'Below top ' + run.config.k + ' after fusion'
    for (const rows of Object.values(run.branches)) {
      for (const row of rows) outcomes.set(row.passage_id, excluded)
    }
  }
  for (const m of run.reranker?.movements ?? []) {
    const pool = run.config.mmr_pool
    const outcome = pool === null ? 'below top ' + run.config.k :
      m.after_rank <= pool ? 'not selected by MMR' : 'outside MMR pool'
    outcomes.set(m.passage_id, 'Reranked #' + m.after_rank + ' · ' + outcome)
  }
  for (const d of run.context.decisions) {
    outcomes.set(d.passage_id, 'Final #' + d.rank + ' · ' + membership(d))
  }
  return outcomes
}

export function Budget({ run, label }: { run: Run; label: string }) {
  const { used_tokens, cap_tokens, supplied_ids } = run.context
  return <span className="usage">
    <strong>{label}</strong>
    <span>{run.results.length} ranked <span className="dot">·</span> {supplied_ids.length} selected</span>
    {used_tokens === null ? <span>Ranking only</span> : <>
      <span>{used_tokens.toLocaleString('en-US')} / {cap_tokens.toLocaleString('en-US')} tokens</span>
      <progress aria-label={label + ' context tokens used'} max={cap_tokens} value={used_tokens} />
    </>}
  </span>
}

export function RewriteDetails({ run }: { run: Run }) {
  const r = run.rewrite
  return <p className="run-meta">Query rewriting · {r.requested ? <>
    {r.status === 'fallback' ? 'Original used (' + r.reason!.replaceAll('_', ' ') + ')' : r.applied ? 'Applied' : 'Unchanged'}
    {' · '}{r.latency_ms.toFixed(2)} ms · {r.model} · {r.prompt_version}
    {r.applied && <><br />Retrieval query · “{r.effective_query}”</>}
  </> : 'Off'}</p>
}

export function Summary({ run, outcomes }: { run: Run; outcomes: Map<string, string> }) {
  const c = run.config
  const kept = new Set(run.results.map(h => h.passage_id))
  return (
    <details className="run-details">
      <summary>Run details</summary>
      <p className="run-query">“{c.query}”</p>
      <RewriteDetails run={run} />
      <p className="run-meta">{modeNames[c.mode]}{c.dense_backend && ' · ' + engines[c.dense_backend]}
        {c.mode === 'hybrid' && ' · depth ' + c.component_depth + ' · constant ' + c.rrf_constant}
        {run.reranker && ' · MiniLM reranked ' + run.reranker.movements.length + ' candidates'}
        {' · '}{datasetNames.get(run.dataset_id) ?? run.dataset_id} · {c.document_ids?.[0] ?? 'All documents'}
        {' · k = '}{c.k} · {run.results.length} ranked · {run.context.supplied_ids.length} selected</p>
      <p><strong>Candidate retrieval</strong> · {outcomes.size} distinct {outcomes.size === 1 ? 'passage' : 'passages'} across the returned lists.
        {' '}A paper filter applies before retrieval.</p>
      {c.mode === 'hybrid' && <p><strong>Fusion</strong> · RRF adds 1 / ({c.rrf_constant} + rank) for each
        list containing a passage. A missing entry contributes zero.</p>}
      {Object.entries(run.branches).map(([name, rows]) => <details key={name}>
        <summary>{name === 'lexical' ? 'BM25' : 'Cosine'} candidates · {rows.length}</summary>
        {rows.map(h => <small key={h.passage_id}>#{h.rank} · {h.score} {h.contribution !== null && '· RRF +' + h.contribution}
          {' · '}{outcomes.get(h.passage_id)} · {h.passage_id}</small>)}
      </details>)}
      {run.reranker ? <>
        <p><strong>Reranking</strong> · MiniLM rescores the first {run.reranker.movements.length} candidates before the cutoff.</p>
        <p>Pool rank → reranked position · raw MiniLM logit</p>
        <small>{run.reranker.model} · {run.reranker.revision}</small>
        {run.reranker.movements.map(m => <small key={m.passage_id}>
          #{m.before_rank} → #{m.after_rank} · {m.score.toFixed(4)} · {kept.has(m.passage_id) ? 'Kept' : 'Below cutoff'} · {m.passage_id}
        </small>)}
      </> : <p><strong>Reranking</strong> · Off</p>}
      {c.mmr_pool !== null && run.reranker && <p><strong>MMR selection</strong> · Chose {run.results.length} of the first{' '}
        {Math.min(c.mmr_pool, run.reranker.movements.length)} reranked passages in MMR order.
        {' '}Relevance uses {c.mmr_relevance === 'cross_encoder' ? 'cross-encoder scores scaled to 0–1 within the pool' : 'query cosine similarity'}.
        Redundancy uses passage cosine similarity.</p>}
      <p><strong>Final ranking</strong> · Top {c.k} kept {run.results.length} {run.results.length === 1 ? 'passage' : 'passages'}.
        Only final matches enter packing.</p>
      <p><strong>Packing</strong> · {c.expansion === 'flat' ? 'Matches only' : c.expansion === 'parent' ? 'Parent with fallback' : 'Adjacent passages'}.
        The budget covers the entire JSON envelope and special tokens.
        {run.mmr && c.mmr_pool === null && ' MMR changes the order of packing attempts while preserving ranks.'}</p>
      <p>Retrieval {run.retrieval_ms.toFixed(2)} ms · Packing {run.packing_ms.toFixed(2)} ms</p>
      <p>{Object.entries(run.timings_ms).map(([stage, ms]) => stage + ' ' + ms.toFixed(2) + ' ms').join(' · ')}</p>
      {run.encoder && <small>{run.encoder.model} · {run.encoder.revision}</small>}
      {run.qdrant && <small>Collection {run.qdrant.collection} · {run.qdrant.exact ? 'Exact' : 'ef ' + run.qdrant.ef}</small>}
      <small>Counter revision {run.context.counter_revision}</small>
      {run.mmr && <p>MMR λ {c.mmr_lambda} · Packing order {run.mmr.map(id =>
        '#' + run.results.find(h => h.passage_id === id)!.rank).join(', ')}</p>}

      <small>Request {run.request_id}</small>
      <small>Dataset {run.dataset_id} · {c.bundle_alias}</small>
      <small>Bundle {run.bundle_id}</small>
      <button className="save-run" onClick={() => saveRun(run)}>Save run JSON (redacted)</button>
      <details><summary>Include private text…</summary>
        <p>The full export contains your original and retrieval queries, paper details and retrieved text. Keep it private.</p>
        <button className="save-run" onClick={() => saveRun(run, true)}>Save full text JSON</button>
      </details>
    </details>
  )
}
