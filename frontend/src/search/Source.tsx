import type { ReactNode } from 'react'
import { PdfLink } from '../PdfReader'
import { paperTitle } from '../collectionNames'
import type { Hit, Run } from '../api/search'

function passagePath(run: Run, hit: Hit) {
  return '/search/pdf/' + [run.config.bundle_alias, run.bundle_id, hit.passage_id].map(encodeURIComponent).join('/')
}

export function titleOf(hit: Hit) {
  return paperTitle(hit.document_id, typeof hit.attribution === 'string' ? hit.title || 'Untitled paper' : hit.attribution.title)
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

export function Source({ hit, run, children }: { hit: Hit; run: Run; children?: ReactNode }) {
  const loc = hit.locator
  const credit = hit.attribution
  const authors = typeof credit === 'string' ? credit : credit.authors.length > 3
    ? credit.authors[0] + ' et al.' : credit.authors.join(' · ')
  const pages = loc.kind === 'pdf_slices'
    ? [...new Set(loc.spans.flatMap(s => s.locations.flatMap(l => l.page ? [l.page] : [])))] : []
  return <details className="source-info">
    <summary>Match details</summary>
    {children}
    <p className="hint">{authors}{typeof hit.license !== 'string' && hit.license.identifier &&
      hit.license.terms_url && ' · ' + hit.license.identifier}</p>
    {typeof credit !== 'string' && <p className="hint">{credit.copyright_notice} {credit.change_notice}</p>}
    {loc.kind === 'pdf_page' &&
      <PdfLink title={titleOf(hit)} className="source"
        href={passagePath(run, hit) + '/' + loc.value + '?original=true#page=' + loc.value}>
        Unmarked original at page {loc.value}
      </PdfLink>}
    {loc.kind === 'pdf_slices' && (pages.length ? pages : [null]).map(page =>
      <PdfLink title={titleOf(hit)} key={page ?? 'original'} className="source"
        href={'/collections/' + hit.dataset_id.slice(2) + '/documents/' + hit.document_id + '/source' + (page ? '#page=' + page : '')}>
        Unmarked original{page ? ' at page ' + page : ''}
      </PdfLink>)}
  </details>
}
