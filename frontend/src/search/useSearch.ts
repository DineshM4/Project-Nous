import { useEffect, useRef, useState } from 'react'
import { StaleBundle } from '../api/client'
import { search, type Bundle, type Run } from '../api/search'

// One instance per build. Keep only the last two successful runs.
export function useSearch(corpus: Bundle, initial: Run | undefined, refresh: () => void, onSuccess: () => void) {
  const [runs, setRuns] = useState<Run[]>(initial ? [initial] : [])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  const [draft, setDraft] = useState(false)
  useEffect(() => () => current.current?.abort(), [])

  function resetRequest() {
    current.current?.abort()
    setPending(false)
    setError('')
  }

  function edit() {
    resetRequest()
    setDraft(true)
  }

  async function execute(config: Run['config'], reuse?: Run['rewrite']) {
    resetRequest()
    const request = new AbortController()
    current.current = request
    setPending(true)
    try {
      const run = await search(corpus, config, request.signal, reuse)
      if (!request.signal.aborted) {
        setDraft(false)
        setRuns(last => [run, ...last.slice(0, 1)])
        onSuccess()
      }
    } catch (err) {
      if (!request.signal.aborted && err instanceof StaleBundle) {
        setRuns([])
        setError(err.message)
        refresh()
        return
      }
      if (!request.signal.aborted) setError(err instanceof TypeError || !(err instanceof Error)
        ? 'Search is unavailable. Check the local service and retry.' : err.message)
    } finally {
      if (!request.signal.aborted) setPending(false)
    }
  }

  return { runs, draft, pending, error, execute, edit, resetRequest, setError }
}
