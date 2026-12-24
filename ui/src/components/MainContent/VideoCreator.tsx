import { useEffect, useState } from 'react'
import { fetchJobStatus } from '../../api/client'
import type { OutputMetadata } from '../../types'

const creators = new Map<string, string>()

export function VideoCreator({ meta }: { meta: OutputMetadata | null | undefined }) {
  const id = meta?.director_pipeline_id || meta?.job_id
  const [result, setResult] = useState<{ id: string; name: string }>()

  useEffect(() => {
    if (!id || creators.has(id)) return
    let active = true
    fetchJobStatus(id).then(job => {
      const name = job.user?.trim()
      if (!name || job.job_id !== id) return
      creators.set(id, name)
      if (active) setResult({ id, name })
    }).catch(error => console.debug('Video submitter unavailable', id, error))
    return () => { active = false }
  }, [id])

  const name = id && (result?.id === id ? result.name : creators.get(id))
  return name ? <span title={`Submitted by ${name}`}> &middot; <bdi>{name}</bdi></span> : null
}
