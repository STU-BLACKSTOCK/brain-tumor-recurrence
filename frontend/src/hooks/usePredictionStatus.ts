import { useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../services/api'
import type { PredictionStatus } from '../types/api'

const TERMINAL = ['completed', 'failed']

/** Polls the backend for real pipeline status. Nothing is inferred client-side. */
export function usePredictionStatus(id: string | undefined, intervalMs = 1000) {
  const [status, setStatus] = useState<PredictionStatus | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [connectionLost, setConnectionLost] = useState(false)
  const receivedAt = useRef(Date.now())

  useEffect(() => {
    if (!id) return
    let stop = false
    let timer: number | undefined
    let failures = 0
    const tick = async () => {
      try {
        const s = await api.getStatus(id)
        if (stop) return
        receivedAt.current = Date.now()
        failures = 0
        setConnectionLost(false)
        setError(null)
        setStatus(s)
        if (TERMINAL.includes(s.status)) return
      } catch (e) {
        if (stop) return
        if (e instanceof ApiError && e.status === 404) { setError(e); return }
        failures++
        if (failures >= 3) setConnectionLost(true)
      }
      timer = window.setTimeout(tick, intervalMs)
    }
    tick()
    return () => { stop = true; window.clearTimeout(timer) }
  }, [id, intervalMs])

  return { status, error, connectionLost, receivedAt }
}
