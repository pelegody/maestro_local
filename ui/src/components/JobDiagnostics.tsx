import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

export function JobDiagnostics({ jobId, failed = false }: { jobId: string; failed?: boolean }) {
  const [copiedId, setCopiedId] = useState('')
  const [error, setError] = useState('')

  const copyId = async () => {
    setError('')
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(jobId)
      } else {
        const input = document.createElement('textarea')
        input.value = jobId
        input.style.position = 'fixed'
        input.style.opacity = '0'
        document.body.appendChild(input)
        try {
          input.select()
          if (!document.execCommand('copy')) throw new Error('Copy unavailable; select the job ID and copy it manually.')
        } finally {
          input.remove()
        }
      }
      setCopiedId(jobId)
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : String(cause)
      console.error('Could not copy job ID:', cause)
      setError(message)
    }
  }

  return <div className="flex flex-wrap items-center gap-2 text-[11px] text-text-secondary">
    <span>Job ID: <code className="select-all">{jobId}</code></span>
    <button type="button" onClick={() => void copyId()} title="Copy job ID"
      aria-label={`Copy job ID ${jobId}`} className="flex items-center gap-1 hover:text-text-primary">
      {copiedId === jobId ? <Check size={12} /> : <Copy size={12} />}
      {copiedId === jobId ? 'Copied' : 'Copy'}
    </button>
    {failed && /^[0-9a-f]{8}$/.test(jobId) && <a
      href={`/api/v1/gpus/jobs/${jobId}/failure-report`}
      className="text-accent-blue hover:underline">
      Download failure report
    </a>}
    {error && <span role="alert" className="text-red-400">{error}</span>}
  </div>
}
