import limits from '../limits.json'
import { z } from 'zod'
import { ApiError, json } from './client'
import { backend, digest, id, mode, offset, positive, retiredMessage, slice, vectorError, vectorMessages } from './shared'

const member = z.object({
  document_id: digest, sha256: digest, source_kind: z.enum(['upload', 'arxiv']), reference: id,
  page_count: positive, size_bytes: positive, acquired_at: id, revision: id.nullable(),
  title: z.string().nullish(), warnings: z.array(id).optional(),
})
const collection = z.object({
  id, name: id, bundle_alias: id, read_only: z.boolean(), vector_error: vectorError,
  pending: z.object({ preset: id, model: id, chunk_profile: id }).nullish(),
  status: z.enum(['ready', 'empty', 'dirty', 'building', 'failed', 'unavailable', 'retired']),
  member_count: offset, passage_count: offset, active_digest: digest.nullable(), last_error: id.nullish(),
  chunking: z.object({
    profile: id, limit: positive, parent_limit: positive, overlap: offset.nullable(),
    boundary_model: id.nullable(), threshold: z.number().nullable(),
  }).optional(),
  preset: id, model: id.nullable(), chunk_profile: id.nullish(), modes: z.array(mode), dense_backends: z.array(backend),
}).refine(c => {
  if (c.status !== 'retired' && (c.status === 'ready') !== !!c.active_digest) return false
  if (c.bundle_alias === c.id) {
    return c.read_only && /^[\w-]+$/.test(c.id) && ['ready', 'unavailable'].includes(c.status)
  }
  return /^[a-f0-9]{32}$/.test(c.id) && c.bundle_alias === 'u_' + c.id &&
    c.status !== 'unavailable' && c.read_only === (c.status === 'retired')
})
const detail = z.object({ members: z.array(member) })
const inspection = z.object({
  bundle_id: digest.nullable(),
  inspection: z.object({
    document_id: digest, sha256: digest, warnings: z.array(id), extraction_id: digest,
    elements: z.array(z.object({
      element_id: digest, ordinal: offset, kind: id, text: z.string(), eligible: z.boolean(),
      page_range: z.tuple([positive, positive]), warnings: z.array(id),
    })),
  }),
  children: z.array(z.object({ passage_id: digest, ordinal: offset, spans: z.array(slice).min(1) })),
})
const summary = collection.and(z.object({ members: z.array(z.object({ id, title: id })).optional() }))
export type Collection = z.infer<typeof summary>
export type Member = z.infer<typeof member>
export type Inspection = z.infer<typeof inspection>

const libraryMessages = {
  retired_encoder: retiredMessage,
  stale_bundle: 'Collection changed. Refresh the library and check the build.',
  download_failed: 'Check the arXiv link and connection or import a local PDF.',
  intake_unavailable: 'Install the intake or ingestion group before importing.',
  assets_unavailable: 'Install the ingestion group and verify pinned Docling and tokenizer files.',
  memory_limit: 'Free memory or try a smaller PDF.',
  parser_timeout: 'Extraction timed out. Try a smaller PDF.',
  parser_failed: 'Extraction failed. Inspect the PDF and check Docling before retrying.',
  ...vectorMessages,
  source_changed: 'Verify the original PDF against a backup before retrying.',
  cleanup_failed: 'Check membership and retry library cleanup with the server stopped.',
  busy: 'The library is busy. Retry when the current operation finishes.',
  forbidden: 'Use the local application origin.',
  invalid_request: 'Check the collection settings or arXiv link.',
  invalid_document: 'Check the link or choose an unencrypted PDF with selectable text and up to ' + limits.pdfPages + ' pages.',
  too_large: 'Choose a PDF up to ' + limits.pdfMiB + ' MiB or a shorter arXiv link.',
  invalid_type: 'Choose a PDF or enter an HTTPS arXiv link.',
  service_unavailable: 'Check local dependencies and source files, then retry.',
  not_found: 'This resource is no longer available. Refresh the library.',
}

function library(path: string, init: RequestInit) {
  return json('/collections' + path, { cache: 'no-store', ...init }, libraryMessages)
}

export async function listCollections(signal: AbortSignal) {
  return z.array(summary).parse(await library('', { signal }))
}

export async function members(c: Collection, signal: AbortSignal) {
  const body = await library('/' + c.id, { signal })
  const current = collection.parse(body)
  const docs = detail.parse(body).members
  if (current.id !== c.id || current.active_digest !== c.active_digest || current.status !== c.status ||
      docs.length !== c.member_count) throw new ApiError('Collection changed. Refresh the library.')
  return docs
}

export async function inspect(c: Collection, doc: Member, signal: AbortSignal) {
  const data = inspection.parse(await library('/' + c.id + '/documents/' + doc.document_id, { signal }))
  const info = data.inspection
  const elements = new Map(info.elements.map(e => [e.element_id, e]))
  if (info.document_id !== doc.document_id || info.sha256 !== doc.sha256 || data.bundle_id !== c.active_digest ||
      info.elements.some((e, i) => e.ordinal !== i) || data.children.some((child, i) =>
        child.ordinal !== i || child.spans.some(s => !elements.has(s.element_id)))) {
    throw new ApiError('The inspection does not match this document. Refresh the library.')
  }
  return data
}

export async function change(path: string, data?: File | Record<string, unknown>) {
  const init: RequestInit = data instanceof File
    ? { method: 'POST', body: data, headers: { 'Content-Type': 'application/pdf', 'X-Filename': encodeURIComponent(data.name) } }
    : data ? { method: 'POST', body: JSON.stringify(data), headers: { 'Content-Type': 'application/json' } }
      : { method: 'DELETE' }
  const body = await library(path, init)
  const status = z.object({ cleanup_pending: z.boolean().optional() }).parse(body)
  if (status.cleanup_pending) return { message: 'Cleanup pending. Stop the service and retry library cleanup in the CLI.' }
  if (path.endsWith('/documents')) {
    const imported = z.object({ member, duplicate: z.boolean() }).parse(body)
    return { message: imported.duplicate ? 'Already in this collection.' : 'Document imported. Build to search it.' }
  }
  if (!data) return { message: 'Removed from the library.' }
  const c = collection.parse(body)
  return { alias: c.bundle_alias, message: path ? 'Collection ready.' : 'Collection created. Import your first paper.' }
}
