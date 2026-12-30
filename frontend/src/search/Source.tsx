import type { ReactNode } from 'react'
import { PdfLink } from '../PdfReader'
import { paperTitle } from '../collectionNames'
import type { Hit, Run } from '../api/search'

function passagePath(run: Run, hit: Hit) {
  return '/search/pdf/' + [run.config.bundle_alias, run.bundle_id, hit.passage_id].map(encodeURIComponent).join('/')
}

function titleOf(hit: Hit) {
  return paperTitle(hit.document_id, typeof hit.attribution === 'string' ? hit.title ?? 'Source PDF' : hit.attribution.title)
}

export function PassageLinks({ hit, run, quote, citation }: { hit: Hit; run: Run; quote?: string; citation?: number }) {
  const loc = hit.locator
  if (loc.kind === 'dataset_record') return null
  const offset = quote ? hit.text.indexOf(quote) : -1
  const start = offset < 0 ? 0 : Array.from(hit.text.slice(0, offset)).length
  const end = start + Array.from(offset < 0 ? hit.text : quote!).length
  const range = offset < 0 || quote === hit.text ? '' : '?start=' + start + '&end=' + end
  const pages = new Set<number>()
  if (loc.kind === 'pdf_page') pages.add(loc.value)
  else {
    let position = 0
    for (const span of loc.spans) {
      const stop = position + span.end - span.start
      if (start < stop && end > position) {
        for (const l of span.locations) if (l.page) pages.add(l.page)
      }
      position = stop + 1
    }
  }
  if (!pages.size) return <PdfLink title={titleOf(hit)}
    href={'/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source'}>{citation ? '[' + citation + ']' : 'Open PDF'}</PdfLink>
  const path = passagePath(run, hit)
  const top = loc.kind === 'pdf_page' ? Math.max(0, Math.floor(loc.source_spans[0].bbox[1]) - 55) : 0

  return <>{[...pages].slice(0, citation ? 1 : undefined).map(page => <PdfLink title={titleOf(hit)} className={citation ? 'citation' : 'source'} key={page}
    href={path + '/' + page + range + '#page=' + page} top={top}>
      {citation ? '[' + citation + ']' : 'Open PDF at page ' + page}
    </PdfLink>)}</>
}

export function Source({ hit, run, expanded = false, children }: { hit: Hit; run: Run; expanded?: boolean; children?: ReactNode }) {
  const loc = hit.locator
  const credit = hit.attribution
  if (loc.kind === 'pdf_slices') {
    const source = '/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source'
    const pages = [...new Set(loc.spans.flatMap(s => s.locations.flatMap(l => l.page ? [l.page] : [])))]
    return <details className="source-info"><summary>Source details</summary>
      {(pages.length ? pages : [null]).map(page =>
        <PdfLink title={titleOf(hit)} key={page ?? 0} className="source" href={source + (page ? '#page=' + page : '')}>
          Unmarked original{page ? ' at page ' + page : ''}
        </PdfLink>)}
      {children}
      <blockquote>{hit.text}</blockquote>
      <small>{hit.document_id}{!expanded && ' · Passage ' + hit.passage_id}</small>
      <p>Revision {loc.revision} · {typeof credit === 'string' && credit}</p>
      {!expanded && <small>Content SHA-256 {hit.content_sha256}</small>}
      {loc.spans.map(s => <p key={s.element_id}>Element {s.element_id} [{s.start}, {s.end}) · {
        s.locations.map(l => l.page ? 'Page ' + l.page + ' (' + l.precision + ')' : 'Document').join(', ')
      }</p>)}
    </details>
  }
  return <details className="source-info">
    <summary>{loc.kind === 'pdf_page' ? 'Source details' : 'Open record ' + loc.record_id}</summary>
    {loc.kind === 'pdf_page' &&
      <PdfLink title={titleOf(hit)} className="source"
        href={passagePath(run, hit) + '/' + loc.value + '?original=true#page=' + loc.value}>
        Unmarked original at page {loc.value}
      </PdfLink>}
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
}
