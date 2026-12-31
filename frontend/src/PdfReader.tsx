import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react'

type DocumentView = { url: string; title: string; trigger: HTMLAnchorElement; top: number }
const Reader = createContext<(view?: DocumentView) => void>(() => {})

export function PdfLink({ href, title, children, className, top = 0 }: {
  href: string; title: string; children: ReactNode; className?: string; top?: number
}) {
  const open = useContext(Reader)
  return <a href={href} className={className} aria-controls="pdf-reader" onClick={event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    open({ url: href, title, top, trigger: event.currentTarget })
  }}>{children}</a>
}

// Drop the previous document when the search or collection changes.
export function useResetReader(identity: string | undefined) {
  const open = useContext(Reader)
  useEffect(() => () => open(), [identity, open])
}

export function PdfReader({ children }: { children: ReactNode }) {
  const [doc, open] = useState<DocumentView>()
  const close = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLElement>(null)
  const [width, setWidth] = useState(0)
  const scale = Math.min(100, Math.round(width / 8.5))
  // Firefox's PDF viewer measures XYZ offsets from the bottom. The index stores
  // top-down positions without page heights, so fit the actual page in Firefox.
  const view = navigator.userAgent.includes('Firefox/')
    ? 'pagemode=none&zoom=page-fit'
    : 'navpanes=0&zoom=' + scale + ',0,' + doc?.top
  const src = doc && doc.url + (doc.url.includes('#') ? '&' : '#') + view

  useEffect(() => {
    if (!doc) return
    const resize = new ResizeObserver(([entry]) => {
      setWidth(entry.contentRect.width)
      doc.trigger.scrollIntoView({ block: 'center' })
    })
    resize.observe(panel.current!)
    close.current?.focus({ preventScroll: true })
    function dismiss(event: KeyboardEvent) {
      if (event.key === 'Escape' && !document.querySelector('dialog[open]')) close.current?.click()
    }
    window.addEventListener('keydown', dismiss)
    return () => {
      resize.disconnect()
      window.removeEventListener('keydown', dismiss)
    }
  }, [doc])

  return <Reader.Provider value={open}>
    <div className={doc ? 'workspace split' : 'workspace'}>
      <div className="workspace-content">{children}</div>
      {doc && <aside ref={panel} className="pdf-reader" id="pdf-reader" aria-label="PDF reader">
        <div className="reader-bar">
          <strong title={doc.title}>{doc.title}</strong>
          <a href={doc.url} download="Nous.pdf">Download</a>
          <button ref={close} aria-label="Close PDF" onClick={() => {
            open(undefined)
            requestAnimationFrame(() => doc.trigger.focus())
          }}>×</button>
        </div>
        {src && scale > 0 && <iframe key={src} title="Source PDF" src={src} referrerPolicy="no-referrer" />}
      </aside>}
    </div>
  </Reader.Provider>
}
