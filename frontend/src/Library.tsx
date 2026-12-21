import { useEffect, useState, type FormEvent } from 'react'
import { change, inspect, listCollections, members, type Collection, type Inspection, type Member } from './searchApi'

const benchmarks: Record<string, string> = { fixture: 'Synthetic papers', papers: 'Approved papers', scifact: 'BEIR SciFact' }
const isPrivate = (c: Collection) => c.bundle_alias === 'u_' + c.id

function selection(items: Collection[], alias: string) {
  return items.find(item => item.bundle_alias === alias) ?? items.find(item => isPrivate(item) || item.status === 'ready')
}

const title = (c: Collection) => isPrivate(c) ? c.name : benchmarks[c.id] ?? c.name
const failure = (e: unknown) => e instanceof Error && e.name === 'Error' ? e.message : 'Could not read the library. Check the local service.'

function Settings({ collection }: { collection?: Collection }) {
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
        <option value="minilm">Shared · 224 tokens</option>
        <option value="bge-base">Native · 384 tokens</option>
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
    <h3>{doc.title || doc.reference}</h3>
    <p className="hint">{doc.source_kind} · {doc.reference} · {doc.revision ?? 'SHA-256 below'} · {doc.page_count} pages · {Math.ceil(doc.size_bytes / 1024)} KiB</p>
    <small>{doc.sha256}</small>
    {doc.warnings?.map(w => <p key={w}>{w}</p>)}
    <div className="actions">
      <a target="_blank" rel="noreferrer" href={'/collections/' + c.id + '/documents/' + doc.document_id + '/source'}>Open PDF ↗</a>
      {remove && <>
        <button onClick={() => { show(!open); fail(''); set(undefined) }}>{open ? 'Close structure' : 'Inspect structure'}</button>
        <button className="danger" onClick={remove}>Remove document</button>
      </>}
    </div>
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
  const projected = c?.dense_backends.includes('qdrant')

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

  return <main className="lab">
    <h1>Library</h1>
    <p className="intro">Organize local PDFs and arXiv papers into searchable collections.</p>
    {error && <div role="alert" className="error">{error}</div>}
    {(pending || notice) && <p className="notice" role="status">{pending || notice}</p>}
    <fieldset className="workspace shelf" disabled={!!pending}>
      <aside className="library">
        <h2>Your collections</h2>
        {!pending && !items.some(isPrivate) && <p className="hint">Create a collection to import your first PDF or arXiv paper.</p>}
        {items.map(item => <button className="pick" aria-pressed={item === c} key={item.id}
          onClick={() => { if (item !== c) { progress('Loading…'); setItems([]); setDocs([]); select(item.bundle_alias); fail(''); notify('') } }}>
          {title(item)}<span>{isPrivate(item) ? 'Private' : 'Benchmark · read only'} · {item.status}</span>
        </button>)}
        <button className="save-run" onClick={() => { progress('Refreshing…'); setItems([]); fail(''); notify(''); refresh(v => v + 1) }}>Refresh library</button>
        <form name="create" className="method" onSubmit={submit}>
          <label>Collection name<input name="name" required maxLength={120} placeholder="New collection" /></label>
          <Settings />
          <button className="run-search">Create collection</button>
        </form>
      </aside>
      {c ? <div key={c.id} className="library">
        <div className="results-title"><h2>{title(c)}</h2>
          {c.status === 'ready' && <button className="run-search" onClick={() => explore(c.bundle_alias)}>Explore collection →</button>}
        </div>
        <div>
          <p>{isPrivate(c) ? 'Private' : 'Read-only benchmark'} · {c.status} · {c.member_count} documents · {c.passage_count} chunks</p>
          <p className="hint">{[c.preset, c.model, ...c.modes, ...c.dense_backends].filter(Boolean).join(' · ')}</p>
          {c.chunking && <p className="hint">
            {c.model !== 'lexical' && <>{c.model} embeddings · </>}
            {c.chunking.profile} tokenizer · Child cap {c.chunking.limit} · Parent cap {c.chunking.parent_limit}
            {c.chunking.overlap !== null && ' · Overlap ' + c.chunking.overlap}
            {c.chunking.boundary_model && ' · Boundaries ' + c.chunking.boundary_model + ' at ' + c.chunking.threshold}
          </p>}
          {c.status === 'building' && <p>Wait for the build to finish, then refresh the library.</p>}
          {c.status === 'retired' && <p>Open each PDF below to save a copy. The original collection stays read-only.</p>}
          {c.active_digest && c.status !== 'retired' && <small>Active build {c.active_digest}</small>}
          {c.last_error && <p className="error">{c.last_error}</p>}
        </div>
        {!isPrivate(c) && c.members?.map(p => <div key={p.id}>{p.title}<small>{p.id}</small></div>)}
        {isPrivate(c) && c.read_only && docs.map(doc => <Document key={doc.document_id} doc={doc} c={c} />)}
        {!c.read_only && c.status !== 'building' && <>
          <h2>Import a paper</h2>
          <form name="upload" className="intake" onSubmit={submit}>
            <label>PDF · up to 32 MiB and 100 pages<input type="file" name="pdf" required accept="application/pdf" /></label>
            <button className="run-search">Import PDF</button>
          </form>
          <form name="arxiv" className="intake" onSubmit={submit}>
            <label>arXiv link<input name="arxiv" type="url" required maxLength={256} placeholder="https://arxiv.org/abs/…" /></label>
            <button className="run-search">Import from arXiv</button>
          </form>
          {docs.map(doc => <Document key={doc.document_id} doc={doc} c={c}
            remove={() => apply('Remove ' + doc.reference + '?', path + '/documents/' + doc.document_id)} />)}
          <form name="build" className="method" onSubmit={submit}>
            <Settings key={c.id + c.model + c.preset + c.chunk_profile} collection={c} />
            <button className="run-search" disabled={!c.member_count}>{c.status === 'failed' ? 'Retry build' : c.active_digest ? 'Rebuild' : 'Build index'}</button>
          </form>
          {c.active_digest && <small>Changes to the preset or encoder take effect after a rebuild.</small>}
          <div className="actions">
            {c.status === 'ready' && c.modes.includes('dense') && <>
              {!projected && <button onClick={() => apply('Verifying projection…', path + '/projection', {})}>Enable Qdrant</button>}
              <button onClick={() => {
                if (window.confirm('Rebuild this collection’s owned Qdrant projection?')) {
                  apply('Repairing projection…', path + '/projection', { repair: true })
                }
              }}>Repair Qdrant</button>
            </>}
            <button className="danger" onClick={() => apply('Remove collection “' + c.name + '”?', path)}>Remove collection</button>
          </div>
        </>}
      </div> : !pending && <div className="examples"><div className="example-heading"><div>
        <h2>Import your first paper</h2><p>Choose a name and create a collection. Add a PDF with selectable text, then build its index to explore the evidence.</p>
      </div></div></div>}
    </fieldset>
  </main>
}
