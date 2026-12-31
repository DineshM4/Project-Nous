import type { Run } from '../api/search'
import { Source, PassageLinks } from './Source'

export function Evidence({ run }: { run: Run }) {
  return run.context.evidence.map((e, i) => {
    const hits = e.match_ids.map(id => run.results.find(h => h.passage_id === id)!)
    const citedBy = run.answer?.claims.flatMap((claim, index) => claim.evidence_ids.includes(e.id) ? [index + 1] : [])
    const first = hits[0]
    const title = typeof first.attribution === 'string' ? first.title : first.attribution.title
    return <article key={e.id} id={'evidence-' + e.id}>
      <strong>[{i + 1}] {title ?? e.document_id}</strong>
      {!!run.answer?.claims.length && <p className="hint">{citedBy?.length
        ? 'Cited by ' + (citedBy.length === 1 ? 'claim ' : 'claims ') + citedBy.join(', ')
        : 'Supplied but uncited'}</p>}
      {e.section_paths.map((path, j) => <p className="hint" key={j}>{path.join(' › ')}</p>)}
      {hits.map(h => <div key={h.passage_id}>
        <p className="hint">Matched passage #{h.rank}</p>
        <blockquote>{h.text}</blockquote>
        <PassageLinks hit={h} run={run} />
      </div>)}
      {e.context_only.length > 0 && <><p className="hint">Supplied with expanded context</p><blockquote>{e.text}</blockquote></>}
      <Source run={run} expanded hit={{ ...first, locator: e.locator, text: e.text }} />
      <details><summary>Evidence mapping</summary>
        <small>Evidence {e.id}</small>
        <small>Revision {e.revision} · Extraction {e.extraction_id}</small>
        {e.spans.map(s => <small key={s.element_id}>{s.element_id} [{s.start}, {s.end})</small>)}
        {e.context_only.map(s => <small key={s.element_id + s.start}>Added context · {s.element_id} [{s.start}, {s.end})</small>)}
      </details>
    </article>
  })
}

export function Answer({ run }: { run: Run }) {
  if (!run.answer) return null
  const { status, claims, model, estimated_input_tokens, input_tokens, output_tokens } = run.answer
  const message = {
    supported: 'Cited answer', partial: 'Partial answer', insufficient: 'Insufficient evidence to answer.',
    missing_key: 'No server key configured. Nothing was sent.', unavailable: 'The optional Google SDK is unavailable.',
    timeout: 'The answer request timed out.', quota: 'The provider quota was reached.',
    no_evidence: 'No evidence to send.', limit: 'The answer exceeded the request limits.',
    malformed: 'The answer format was invalid.', invalid_citation: 'The answer cited evidence outside this run.',
    provider_error: 'The answer provider could not complete this request.',
  }[status]
  return <section className="examples answer">
    <h2>{message}</h2>
    {(status === 'insufficient' || status === 'no_evidence') && run.config.document_ids?.length === 1 &&
      <p>Only one paper was searched. Choose <strong>All papers</strong> and run the search again.</p>}
    {claims.length > 0 && <p className="hint">Citation IDs match supplied blocks. Read each block to check whether it supports the claim.</p>}
    {claims.map((claim, i) => <p key={i}><strong>Claim {i + 1}</strong> · {claim.text} {claim.evidence_ids.map(id =>
      <a key={id} href={'#evidence-' + id}>[{run.context.evidence.findIndex(e => e.id === id) + 1}] </a>)}</p>)}
    {estimated_input_tokens !== null && <small>{model} · {input_tokens ?? estimated_input_tokens} {
      input_tokens === null ? 'estimated ' : ''}input tokens{output_tokens !== null && ' · ' + output_tokens + ' output tokens'}</small>}
  </section>
}
