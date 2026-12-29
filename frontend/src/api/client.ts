import { z } from 'zod'

// Only these messages are intended to be rendered. Keep raw transport and schema errors private.
export class ApiError extends Error {}
export class StaleBundle extends ApiError {}

export function failureMessage(error: unknown, fallback: string) {
  return error instanceof ApiError ? error.message : fallback
}

const envelope = z.object({ error: z.object({ code: z.string(), request_id: z.string().regex(/^[a-zA-Z0-9_-]{1,64}$/) }) })

export async function json(path: string, init: RequestInit, messages: Record<string, string> = {}) {
  const response = await fetch(path, init)
  let body: unknown
  try {
    body = await response.json()
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error
    if (response.ok) throw new ApiError('The service returned invalid JSON. Try again.')
  }
  if (!response.ok) {
    const problem = envelope.safeParse(body)
    if (problem.success) {
      const { code, request_id } = problem.data.error
      const Failure = ['stale_bundle', 'retired_encoder'].includes(code) ? StaleBundle : ApiError
      throw new Failure((Object.hasOwn(messages, code) ? messages[code] : 'The request failed.') + ' Request ID: ' + request_id)
    }
    throw new ApiError('The service returned HTTP ' + response.status + '. Try again.')
  }
  return body
}
