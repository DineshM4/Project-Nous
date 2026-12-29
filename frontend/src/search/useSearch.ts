import { useEffect, useRef, useState } from 'react'
import { failureMessage, StaleBundle } from '../api/client'
import { search, type Bundle, type Run } from '../api/search'

// One instance per build. Keep only the last two successful runs.
export function useSearch(corpus: Bundle, initial: Run | undefined, refresh: () => void, onSuccess: () => void) {
  const [runs, setRuns] = useState<Run[]>(initial ? [initial] : [])
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const current = useRef<AbortController | null>(null)
  const [draft, setDraft] = useState(false)
  useEffect(() => () => current.current?.abort(), [])

  function resetRequest(message = '') {
    current.current?.abort()
    setPending(false)
    setError(message)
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
      if (request.signal.aborted) return
      if (err instanceof StaleBundle) {
        setRuns([])
        setError(err.message)
        refresh()
        return
      }
      setError(failureMessage(err, 'Search is unavailable. Check the local service and retry.'))
    } finally {
      if (!request.signal.aborted) setPending(false)
    }
  }

  return { runs, draft, pending, error, execute, edit, reject: resetRequest }
}
