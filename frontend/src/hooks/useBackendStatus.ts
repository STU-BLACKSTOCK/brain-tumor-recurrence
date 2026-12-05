import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { Health, ModelsStatus } from '../types/api'

export function useBackendStatus(intervalMs = 15000) {
  const [health, setHealth] = useState<Health | null>(null)
  const [models, setModels] = useState<ModelsStatus | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)

  useEffect(() => {
    let stop = false
    const load = async () => {
      try {
        const [h, m] = await Promise.all([api.health(), api.modelsStatus()])
        if (!stop) { setHealth(h); setModels(m); setOnline(true) }
      } catch {
        if (!stop) setOnline(false)
      }
    }
    load()
    const t = window.setInterval(load, intervalMs)
    return () => { stop = true; window.clearInterval(t) }
  }, [intervalMs])

  return { health, models, online }
}
