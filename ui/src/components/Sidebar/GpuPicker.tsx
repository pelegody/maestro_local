import { useEffect, useState } from 'react'
import { Cpu } from 'lucide-react'
import { setGpuChoice, useGpuChoice } from '../../lib/gpuChoice'

interface GpuTile { id: number; state: 'free' | 'warm' | 'busy'; user: string | null }

/** GPU + user selector; renders nothing unless the API runs the GPU scheduler. */
export function GpuPicker({ compact = false }: { compact?: boolean } = {}) {
  const choice = useGpuChoice()
  const [open, setOpen] = useState(false)
  const [tiles, setTiles] = useState<GpuTile[] | null>(null)

  useEffect(() => {
    let stop = false
    const load = async () => {
      try {
        const res = await fetch('/api/v1/gpus/state')
        if (!res.ok) { if (!stop) setTiles(null); return }
        const data = await res.json()
        if (!stop) setTiles(data.gpus)
      } catch { /* keep the last snapshot */ }
    }
    void load()
    const timer = window.setInterval(load, 3000)
    return () => { stop = true; window.clearInterval(timer) }
  }, [])

  if (!tiles) return null
  const count = choice.gpus.length
  const label = count ? `${count} GPU${count > 1 ? 's' : ''}` : 'Auto GPU'
  const toggle = (id: number) => setGpuChoice({
    ...choice,
    gpus: choice.gpus.includes(id) ? choice.gpus.filter(g => g !== id) : [...choice.gpus, id],
  })
  const valid = [0, 1, 2, 4, 8].includes(count)

  return <div className="relative shrink-0">
    <button type="button" aria-label="Choose GPUs" aria-haspopup="dialog" aria-expanded={open}
      title={`${count ? `GPUs ${choice.gpus.join(', ')}` : 'Runs on any free GPU'}${choice.user.trim() ? ` · ${choice.user.trim()}` : ''}`}
      onClick={() => setOpen(v => !v)}
      className={`flex ${compact ? 'min-h-7 py-0.5' : 'min-h-11'} items-center gap-1 rounded-lg border px-2 text-xs hover:bg-bg-hover ${valid ? 'border-border text-text-secondary' : 'border-red-500 text-red-400'}`}>
      <Cpu size={15} /><span className={compact ? 'max-w-[110px] truncate' : ''}>{compact ? (count ? choice.gpus.slice().sort((a, b) => a - b).join(',') : 'Auto') : label}{choice.user.trim() ? ` · ${choice.user.trim()}` : ''}</span>
    </button>
    {open && <div role="dialog" aria-label="GPU selection"
      className={`absolute ${compact ? 'top-full right-0 mt-2' : 'bottom-full left-0 mb-2'} z-50 w-64 rounded-lg border border-border bg-bg-secondary p-3 shadow-xl`}>
      <label className="mb-2 block text-xs text-text-secondary">Your name
        <input value={choice.user} onChange={e => setGpuChoice({ ...choice, user: e.target.value })}
          placeholder="shown in the GPU queue" maxLength={40}
          className="mt-1 w-full rounded border border-border bg-bg-tertiary px-2 py-1 text-sm text-text-primary" />
      </label>
      <div className="mb-1 text-xs text-text-secondary">GPUs (none = any one free GPU)</div>
      <div className="grid grid-cols-4 gap-1.5">
        {tiles.map(t => {
          const on = choice.gpus.includes(t.id)
          const busy = t.state === 'busy'
          const status = busy ? `In use${t.user ? ` · ${t.user}` : ''}` : t.state === 'warm' ? 'Model loaded' : 'Available'
          return <button key={t.id} type="button" onClick={() => toggle(t.id)}
            aria-pressed={on}
            aria-label={`GPU ${t.id}: ${status}${on ? ', selected' : ''}`}
            title={`${status}${on ? ' · selected' : ''}`}
            className={`rounded border px-1 py-1.5 text-xs ${on ? 'border-green-500 bg-green-500/15 text-green-300' : 'border-border text-text-secondary'}`}>
            <span className="block">{t.id}</span>
            <span className={`block truncate text-[9px] ${busy ? 'text-red-400' : t.state === 'warm' ? 'text-amber-400' : 'text-indicator-success'}`}>{status}</span>
          </button>
        })}
      </div>
      <div className="mt-1 text-[10px] text-text-secondary">Selected GPUs are green. In-use GPUs show the job owner.</div>
      <div className={`mt-2 text-[11px] ${valid ? 'text-text-secondary' : 'text-red-400'}`}>
        {valid ? '1 GPU works for every model; 2, 4 or 8 only for LTX 2 and H3. Jobs wait while a chosen GPU is busy.'
          : 'Pick 1, 2, 4 or 8 GPUs.'}
      </div>
      <div className="mt-2 flex justify-between text-xs">
        <button type="button" className="text-text-secondary hover:underline" onClick={() => setGpuChoice({ ...choice, gpus: [] })}>Clear</button>
        <a className="text-text-secondary hover:underline" href="/gpus" target="_blank" rel="noreferrer">Queue dashboard</a>
      </div>
    </div>}
  </div>
}
