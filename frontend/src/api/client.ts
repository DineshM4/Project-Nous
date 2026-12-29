import { z } from 'zod'

export class StaleBundle extends Error {}

const envelope = z.object({ error: z.object({ code: z.string(), request_id: z.string() }) })

export async function json(path: string, init: RequestInit, messages: Record<string, string> = {}) {
  const response = await fetch(path, init)
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok) {
    const problem = envelope.safeParse(body)
    if (problem.success) {
      const { code, request_id } = problem.data.error
      const Failure = ['stale_bundle', 'retired_encoder'].includes(code) ? StaleBundle : Error
      throw new Failure((messages[code] ?? 'The request failed.') + ' Request ID: ' + request_id)
    }
    throw new Error('The service returned HTTP ' + response.status + '. Try again.')
  }
  return body
}
