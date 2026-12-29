import { useEffect, useState } from 'react'
import { loadCatalog, type Bundle } from '../api/search'

export function useCatalog(alias: string, select: (alias: string) => void) {
  const [catalog, setCatalog] = useState<Bundle[]>([])
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  const refresh = () => setAttempt(n => n + 1)
  const corpus = catalog.find(item => item.bundle_alias === alias)

  useEffect(() => {
    // The local API can rebuild or remove a collection while this tab stays open.
    // Keep at most one read in flight and pause entirely when the tab is hidden.
    let request: AbortController
    let timer: number
    async function check() {
      window.clearTimeout(timer)
      request?.abort()
      if (document.hidden) return
      request = new AbortController()
      const { signal } = request
      try {
        const items = await loadCatalog(signal)
        if (signal.aborted) return
        setCatalog(items)
        if (!items.some(b => b.bundle_alias === alias)) select(items[0].bundle_alias)
        setError('')
      } catch (err) {
        if (!signal.aborted) setError(err instanceof Error && !(err instanceof TypeError)
          ? err.message : 'Check the local service.')
      } finally {
        if (!signal.aborted) timer = window.setTimeout(check, 2000)
      }
    }
    check()
    window.addEventListener('focus', check)
    document.addEventListener('visibilitychange', check)
    return () => {
      window.removeEventListener('focus', check)
      document.removeEventListener('visibilitychange', check)
      window.clearTimeout(timer)
      request?.abort()
    }
  }, [attempt, alias, select])

  return { catalog, corpus, refresh, error }
}
