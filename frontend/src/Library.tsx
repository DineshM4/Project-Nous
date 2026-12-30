import { failureMessage } from './api/client'
import limits from './limits.json'
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { vectorMessages } from './api/shared'
import { change, inspect, listCollections, members, type Collection, type Inspection, type Member } from './api/library'
import { Icon } from './Icon'
import { PdfLink, useResetReader } from './PdfReader'
import { collectionNames, descriptions, paperTitle } from './collectionNames'

const isPrivate = (c: Collection) => c.bundle_alias === 'u_' + c.id

function selection(items: Collection[], alias: string) {
  return items.find(item => item.bundle_alias === alias) ?? items.find(item => isPrivate(item) || item.status === 'ready')
}

const title = (c: Collection) => isPrivate(c) ? c.name : collectionNames.get(c.id) ?? c.name
const failure = (e: unknown) => failureMessage(e, 'Could not read the library. Check the local service.')

function Settings({ collection }: { collection?: Collection }) {
  if (collection?.pending) collection = { ...collection, ...collection.pending }
  const [lexical, setLexical] = useState(collection?.model === 'lexical')
  const [model, setModel] = useState(collection?.model === 'bge-base' ? 'bge-base' : 'minilm')
  const [preset, setPreset] = useState(collection?.preset ?? 'structure')
  // Older Balanced collections without an explicit profile used native boundaries.
  const profile = collection?.model === 'bge-base' && collection.preset === 'structure'
    ? collection.chunk_profile ?? 'bge-base' : 'minilm'
  return <>
    <div className="limits">
      <label>Preset<select name="preset" value={preset} onChange={e => setPreset(e.target.value)}>
        {['structure', 'fixed', 'sliding', 'semantic'].map(p => <option key={p}>{p}</option>)}
      </select></label>
      <label>Encoder<select name="model" value={model} disabled={lexical} onChange={e => setModel(e.target.value)}>
        <option value="minilm">Lightweight (MiniLM)</option>
        <option value="bge-base">Balanced (BGE-base)</option>
      </select></label>
    </div>
    {!lexical && model === 'bge-base' && preset === 'structure' &&
      <label>Chunk profile<select name="chunk_profile" defaultValue={profile}>
        <option value="minilm">Shared · {limits.chunkTokens.minilm} tokens</option>
        <option value="bge-base">Native · {limits.chunkTokens['bge-base']} tokens</option>
      </select></label>}
    <label className="lexical-only"><input type="checkbox" name="lexical" checked={lexical}
      onChange={e => setLexical(e.target.checked)} /> Lexical only</label>
  </>
}

function Structure({ data }: { data: Inspection }) {
  const { inspection, children } = data
  const mapped = new Map<string, string[]>()
  for (const child of children) for (const s of child.spans) {
    const list = mapped.get(s.element_id) ?? []
    list.push('Chunk ' + (child.ordinal + 1) + ' [' + s.start + ', ' + s.end + ') · ' + child.passage_id)
    mapped.set(s.element_id, list)
  }
  return <section className="structure">
    <h3>Document structure</h3>
    <small>Extraction {inspection.extraction_id}</small>
    {inspection.warnings.map(w => <p key={w}>{w}</p>)}
    {inspection.elements.map(e => <details key={e.element_id}>
      <summary>{e.ordinal + 1} · {e.kind} · p. {e.page_range.join('–')}{!e.eligible && ' · excluded'}</summary>
      <p>{e.text}</p>
      {e.warnings.map(w => <p key={w}>{w}</p>)}
      {mapped.get(e.element_id)?.map(s => <small key={s}>{s}</small>)}
    </details>)}
  </section>
}

function Dialog({ label, action, children }: { label: string; action?: string; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  return <>
    <button type="button" className={action ?? 'more'} aria-label={label} aria-haspopup="dialog"
      onClick={() => dialog.current?.showModal()}>{action ? <><Icon name="add" />{label}</> : '•••'}</button>
    <dialog ref={dialog} aria-label={label} onSubmit={() => dialog.current?.close()}>
      <button type="button" aria-label="Close" onClick={() => dialog.current?.close()}>×</button>
      <h2>{label}</h2>
      {children}
    </dialog>
  </>
}

function Document({ c, doc, remove }: { c: Collection; doc: Member; remove?: () => void }) {
  const [open, show] = useState(false)
  const [data, set] = useState<Inspection>()
  const [error, fail] = useState('')
  useEffect(() => {
    if (!open) return
    const request = new AbortController()
    inspect(c, doc, request.signal).then(result => { if (!request.signal.aborted) set(result) })
      .catch(e => { if (!request.signal.aborted) fail(failure(e)) })
    return () => request.abort()
  }, [open, c, doc])
  return <article className="document">
    <div className="actions">
      <h3><Icon name="pdf" />{doc.title || doc.reference}</h3>
      <PdfLink title={doc.reference} href={'/collections/' + c.id + '/documents/' + doc.document_id + '/source'}>Open PDF</PdfLink>
      {remove && <button aria-expanded={open} onClick={() => { show(!open); fail(''); set(undefined) }}>
        {open ? 'Close structure' : 'Inspect structure'}
      </button>}
      <Dialog label={'Paper details for ' + doc.reference}>
        <p>{doc.source_kind} · {doc.revision ?? 'SHA-256 below'} · {doc.page_count} pages · {Math.ceil(doc.size_bytes / 1024)} KiB</p>
        <small>{doc.sha256}</small>
        {remove && <button className="danger" onClick={remove}>Remove document</button>}
      </Dialog>
    </div>
    {doc.warnings?.map(w => <p key={w}>{w}</p>)}
    {open && (error ? <p role="alert">{error}</p> : data ? <Structure data={data} /> : <p role="status">Reading structure…</p>)}
  </article>
}

function settings(form: FormData) {
  return { model: form.has('lexical') ? 'lexical' : form.get('model'), preset: form.get('preset'),
    chunk_profile: form.get('chunk_profile') }
}

export function Library({ alias, select, explore }: {
  alias: string; select: (id: string) => void; explore: (id: string) => void
}) {
  const [items, setItems] = useState<Collection[]>([])
  const [docs, setDocs] = useState<Member[]>([])
  const [pending, progress] = useState('Loading library…')
  const [error, fail] = useState('')
  const [notice, notify] = useState('')
  const [version, refresh] = useState(0)
  const c = selection(items, alias)
  const path = c ? '/' + c.id : ''
  useResetReader(c?.id + '/' + version)
  const editable = c && !c.read_only && c.status !== 'building'
  const description = c && [c.passage_count + ' chunks', c.preset, c.model, ...c.modes, ...c.dense_backends].filter(Boolean).join(' · ')

  useEffect(() => {
    const request = new AbortController()
    const { signal } = request
    async function load() {
      const rows = await listCollections(signal)
      const current = selection(rows, alias)
      const documents = current && isPrivate(current) ? await members(current, signal) : []
      if (!signal.aborted) { setItems(rows); setDocs(documents) }
    }
    load().catch(e => { if (!signal.aborted) fail(failure(e)) })
      .finally(() => { if (!signal.aborted) progress('') })
    return () => request.abort()
  }, [alias, version])

  async function apply(stage: string, route: string, data?: File | Record<string, unknown>) {
    if (!data && !window.confirm(stage + ' This removes local originals and invalidates the current build.')) return
    progress(data ? stage : 'Removing…')
    fail(''); notify(''); setDocs([]); setItems([])
    try {
      const result = await change(route, data)
      notify(result.message)
      if (result.alias) select(result.alias)
      else if (route === path) select('')
    } catch (e) { fail(failure(e)) }
    finally { refresh(v => v + 1) }
  }

  function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    switch (e.currentTarget.getAttribute('name')) {
      case 'create': return apply('Creating…', '', { name: form.get('name'), ...settings(form) })
      case 'build': {
        const build = settings(form)
        if (c && build.model !== c.model &&
            !window.confirm('Rebuild this collection with the selected encoder and replace its current index?')) return
        return apply('Extracting and indexing papers…', path + '/build', build)
      }
      case 'upload': return apply('Checking PDF…', path + '/documents', form.get('pdf') as File)
      case 'arxiv': return apply('Fetching from arXiv…', path + '/documents', { arxiv: String(form.get('arxiv')).trim() })
    }
  }

  return <main className="shelf">
    <fieldset disabled={!!pending}>
      <div className="results-title">
        <div><h1>Library</h1><p className="intro">Import papers and build a searchable index.</p></div>
        <Dialog label="New collection" action="run-search">
          <form name="create" onSubmit={submit}>
            <label>Collection name<input name="name" required maxLength={120} placeholder="New collection" /></label>
            <Settings />
            <button className="run-search">Create collection</button>
          </form>
        </Dialog>
      </div>
      {error && <div role="alert" className="error">{error}</div>}
      {(pending || notice) && <p className="notice" role="status">{pending || notice}</p>}
      <div className="library">
        <aside className="collections">
          <div className="results-title"><h2>Collections</h2>
            <button aria-label="Refresh library" onClick={() => {
              progress('Refreshing…'); setItems([]); fail(''); notify(''); refresh(v => v + 1)
            }}><Icon name="refresh" /></button>
          </div>
          {[...items].sort((a, b) => Number(isPrivate(b)) - Number(isPrivate(a))).map(item =>
            <button className="pick" aria-pressed={item === c} key={item.id} title={item.status}
              onClick={() => { if (item !== c) { progress('Loading…'); setItems([]); setDocs([]); select(item.bundle_alias); fail(''); notify('') } }}>
              <Icon name={item.read_only ? 'lock' : 'folder'} />
              <span>{title(item)}{item.read_only && <span>Read only</span>}
                {item.status !== 'ready' && item !== c && <span>{item.status}</span>}
              </span>
            </button>)}
        </aside>
        {c ? <section key={c.id}>
          <div className="collection-title">
            <h2>{title(c)}</h2>
            {editable && <Dialog label="Collection actions">
              <p>{c.name}</p>
              {!c.active_digest && <p className="hint">{description}</p>}
              <button className="danger" onClick={() => apply('Remove collection “' + c.name + '”?', path)}>Remove collection</button>
            </Dialog>}
            {c.status === 'ready' && <button className="run-search" onClick={() => explore(c.bundle_alias)}>Explore collection →</button>}
          </div>
          <p className="collection-meta">{isPrivate(c) ? 'Private' : 'Read only'}<span>·</span>{c.member_count} document{c.member_count !== 1 && 's'}</p>
          {!isPrivate(c) && <p className="hint">{descriptions.get(c.id)}</p>}
          {c.status !== 'building' && (editable || docs.length > 0 || !!c.members?.length) && <div className="results-title papers">
            <h3>Papers</h3>
            {editable && <Dialog label="Import paper" action="outline">
              <form name="upload" onSubmit={submit}>
                <label>PDF · up to {limits.pdfMiB} MiB and {limits.pdfPages} pages<input type="file" name="pdf" required accept="application/pdf" /></label>
                <button className="run-search">Import PDF</button>
              </form>
              <form name="arxiv" onSubmit={submit}>
                <label>arXiv link<input name="arxiv" type="url" required maxLength={256} placeholder="https://arxiv.org/abs/…" /></label>
                <button className="run-search">Import from arXiv</button>
              </form>
            </Dialog>}
          </div>}
          {!isPrivate(c) && c.members?.map(p => <div className="document" key={p.id}>{paperTitle(p.id, p.title)}</div>)}
          {isPrivate(c) && c.status !== 'building' && docs.map(doc => <Document key={doc.document_id} doc={doc} c={c}
            remove={editable ? () => apply('Remove ' + doc.reference + '?', path + '/documents/' + doc.document_id) : undefined} />)}
          <div className="index">
            <div className="actions"><h3>Index</h3><span className={c.status}>{{
              dirty: 'Needs indexing', empty: 'Empty', failed: 'Build failed', building: 'Building',
              ready: 'Ready', retired: 'Retired', unavailable: 'Unavailable',
            }[c.status]}</span></div>
            {c.status === 'dirty' && <p>Build the index to include {c.member_count === 1 ? 'this paper' : 'these papers'} in search.</p>}
            {c.status === 'empty' && <p>Import a PDF or arXiv paper to get started.</p>}
            {c.status === 'building' && <p>Wait for the build to finish, then refresh the library.</p>}
            {c.status === 'retired' && <p>Open each PDF to save a copy. The original collection stays read-only.</p>}
            {c.last_error && <p className="error">{c.last_error}</p>}
            {!c.last_error && c.vector_error && <p className="hint">Lexical search only. {vectorMessages[c.vector_error]}</p>}
            {c.pending && c.active_digest && <p className="hint">The last verified build remains active. Retry with the pending settings below.</p>}
            {(!editable || c.active_digest) && <p className="hint">{description}</p>}
            {c.chunking && <p className="hint">
              {c.model !== 'lexical' && <>{c.model} embeddings · </>}
              {c.chunking.profile} tokenizer · Child cap {c.chunking.limit} · Parent cap {c.chunking.parent_limit}
              {c.chunking.overlap !== null && ' · Overlap ' + c.chunking.overlap}
              {c.chunking.boundary_model && ' · Boundaries ' + c.chunking.boundary_model + ' at ' + c.chunking.threshold}
            </p>}
            {c.active_digest && c.status !== 'retired' && <small>Active build {c.active_digest}</small>}
          </div>
          {editable && <>
            <form name="build" onSubmit={submit}>
              <details><summary><Icon name="settings" />Index settings<Icon name="down" /></summary>
                <Settings key={c.id + c.model + c.preset + c.chunk_profile} collection={c} />
                {c.active_digest && <small>Changes to the preset or encoder take effect after a rebuild.</small>}
              </details>
              <button className="run-search" disabled={!c.member_count}>
                {c.pending || c.status === 'failed' ? 'Retry build' : c.active_digest ? 'Rebuild' : 'Build index'}<Icon name="arrow" />
              </button>
            </form>
          </>}
        </section> : !pending && <section>
          <h2>Import your first paper</h2>
          <p>Choose a name and create a collection. Add a PDF with selectable text, then build its index to explore the evidence.</p>
        </section>}
      </div>
    </fieldset>
  </main>
}
