import type { Run } from '../api/search'
import { Source, PassageLinks, titleOf } from './Source'

export function Evidence({ run }: { run: Run }) {
  return run.context.evidence.map((e, i) => {
    const hits = e.match_ids.map(id => run.results.find(h => h.passage_id === id)!)
    const citedBy = run.answer?.claims.flatMap((claim, index) => claim.evidence_ids.includes(e.id) ? [index + 1] : [])
    const first = hits[0]
    return <article key={e.id} id={'evidence-' + (i + 1)}>
      <strong>[{i + 1}] {titleOf(first)}</strong>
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
      <Source run={run} hit={{ ...first, locator: e.locator }} />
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
    {claims.length > 0 && <p className="hint">Select a citation to check the passage behind each claim.</p>}
    {claims.map((claim, i) => <p key={i}><strong>Claim {i + 1}</strong> · {claim.text} {claim.evidence_ids.map(id => {
      const number = run.context.evidence.findIndex(e => e.id === id) + 1
      return <a key={id} href={'#evidence-' + number}>[{number}] </a>
    })}</p>)}
    {estimated_input_tokens !== null && <small>{model} · {input_tokens ?? estimated_input_tokens} {
      input_tokens === null ? 'estimated ' : ''}input tokens{output_tokens !== null && ' · ' + output_tokens + ' output tokens'}</small>}
  </section>
}
