import { useSyncExternalStore } from 'react'

// Per-browser GPU / user choice for the Maestro GPU scheduler (MAESTRO_SCHEDULER=1).
const KEY = 'maestro.gpuChoice'

export interface GpuChoice { user: string; gpus: number[] }

const EMPTY: GpuChoice = { user: '', gpus: [] }
const listeners = new Set<() => void>()

function read(): GpuChoice {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || 'null')
    if (raw && typeof raw === 'object') {
      const gpus = Array.isArray(raw.gpus) ? raw.gpus.filter((g: unknown) => Number.isInteger(g)) : []
      return { user: String(raw.user || ''), gpus }
    }
  } catch { /* fall through */ }
  return EMPTY
}

let cached = read()

export function getGpuChoice(): GpuChoice { return cached }

export function setGpuChoice(next: GpuChoice) {
  cached = { user: next.user, gpus: [...next.gpus].sort((a, b) => a - b) }
  try { localStorage.setItem(KEY, JSON.stringify(cached)) } catch { /* private mode */ }
  listeners.forEach(fn => fn())
}

export function useGpuChoice(): GpuChoice {
  return useSyncExternalStore(
    fn => { listeners.add(fn); return () => { listeners.delete(fn) } },
    getGpuChoice,
  )
}

/** Fields merged into every /api/v1/generate body; empty when nothing was chosen. */
export function gpuChoiceFields(): { gpus?: number[]; user?: string } {
  const { user, gpus } = cached
  return { ...(gpus.length ? { gpus } : {}), ...(user.trim() ? { user: user.trim() } : {}) }
}

/** `?user=` for progress polls the scheduler answers from the worker running this user's call. */
export function gpuUserQuery(): string {
  const user = cached.user.trim()
  return user ? `?user=${encodeURIComponent(user)}` : ''
}
