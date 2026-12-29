import type { ReactNode } from 'react'
import type { Hit } from '../api/search'

export function Source({ hit, expanded = false, children }: { hit: Hit; expanded?: boolean; children?: ReactNode }) {
  const loc = hit.locator
  const credit = hit.attribution
  if (loc.kind === 'pdf_slices') {
    const source = '/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source'
    const pages = [...new Set(loc.spans.flatMap(s => s.locations.flatMap(l => l.page ? [l.page] : [])))]
    return <>
      {(pages.length ? pages : [null]).map(page =>
        <a key={page ?? 0} className="source" target="_blank" rel="noreferrer" href={source + (page ? '#page=' + page : '')}>
        Open private PDF{page ? ' at page ' + page : ''} ↗
      </a>)}
      <details className="source-info"><summary>Source details</summary>
        {children}
        <blockquote>{hit.text}</blockquote>
        <small>{hit.document_id}{!expanded && ' · Passage ' + hit.passage_id}</small>
        <p>Revision {loc.revision} · {typeof credit === 'string' && credit}</p>
        {!expanded && <small>Content SHA-256 {hit.content_sha256}</small>}
        {loc.spans.map(s => <p key={s.element_id}>Element {s.element_id} [{s.start}, {s.end}) · {
          s.locations.map(l => l.page ? 'Page ' + l.page + ' (' + l.precision + ')' : 'Document').join(', ')
        }</p>)}
      </details>
    </>
  }
  return <>
    {loc.kind === 'pdf_page' &&
      <a className="source" target="_blank" rel="noreferrer"
        href={loc.source_link.startsWith('tests/') ? '/' + loc.source_link : loc.source_link}>
        Open PDF at page {loc.value} ↗<span className="sr-only"> (new tab)</span>
      </a>}
    <details className="source-info">
      <summary>{loc.kind === 'pdf_page' ? 'Source details' : 'Open record ' + loc.record_id}</summary>
      {children}
      <blockquote>{hit.text}</blockquote>
      <small>{hit.document_id}{!expanded && ' · Passage ' + hit.passage_id}</small>
      {loc.element_range && <p>Element {loc.element_id} [{loc.element_range.join(', ')})</p>}
      {loc.kind === 'pdf_page'
        ? <p>Revision {loc.revision} · Page {loc.value} · {loc.source_spans.map(s =>
          'Block ' + s.native_block + ' [' + s.start + ', ' + s.end + ')').join(' · ')}</p>
        : <>
          <p>Record {loc.record_id} · Release {loc.release}</p>
          {loc.fields && Object.entries(loc.fields).map(([key, [start, end]]) =>
            <span key={key}>{key} [{start}, {end}) </span>)}
        </>}
      <p>{typeof credit === 'string' ? credit : [credit.authors.join(' · '), credit.copyright_notice,
        credit.change_notice].filter(Boolean).join(' ')}</p>
      <p>{typeof hit.license === 'string' ? hit.license :
        Object.entries(hit.license).filter(([, v]) => v).map(([key, v]) =>
          key.replaceAll('_', ' ') + ' ' + v).join(' · ')}</p>
      <p>{hit.reuse}</p>
      {!expanded && <small>Content SHA-256 {hit.content_sha256}</small>}
    </details>
  </>
}
