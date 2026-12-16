/**
 * Generic hook for async data fetching with loading / error / data states.
 *
 * Usage:
 *   const { data, loading, error, refetch } = useAsync(fetchFn, [deps])
 */

import { useState, useEffect, useCallback, useRef } from 'react'

/**
 * @template T
 * @param {() => Promise<T>} asyncFn
 * @param {unknown[]} [deps=[]]
 * @returns {{ data: T|null, loading: boolean, error: string|null, refetch: () => void }}
 */
export function useAsync(asyncFn, deps = []) {
  const [data,    setData]    = useState(null)
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState(null)
  const mountedRef = useRef(true)

  const run = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const result = await asyncFn()
      if (mountedRef.current) setData(result)
    } catch (err) {
      if (mountedRef.current) setError(err?.message ?? 'Request failed.')
    } finally {
      if (mountedRef.current) setLoading(false)
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  useEffect(() => {
    mountedRef.current = true
    run()
    return () => { mountedRef.current = false }
  }, [run])

  return { data, loading, error, refetch: run }
}
