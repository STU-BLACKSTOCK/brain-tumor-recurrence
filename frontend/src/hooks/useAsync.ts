import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../services/api'

export function useAsync<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [loading, setLoading] = useState(true)
  const fnRef = useRef(fn)
  fnRef.current = fn

  const run = useCallback(() => {
    let cancelled = false
    setLoading(true)
    fnRef.current()
      .then((d) => { if (!cancelled) { setData(d); setError(null) } })
      .catch((e) => { if (!cancelled) setError(e instanceof ApiError ? e : new ApiError('UNKNOWN', String(e), 0)) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [])

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => run(), deps)
  return { data, error, loading, reload: run }
}
