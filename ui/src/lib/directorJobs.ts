import type { GenerationJob } from '../types'

/** Only an active render child of the displayed Director project shares its tile. */
export function isDirectorRenderChild(
  job: GenerationJob,
  pipelineId: string | null,
  pipeline: { status: string } | null,
): boolean {
  return Boolean(
    pipelineId
    && pipeline?.status === 'running'
    && job.directorPipelineId === pipelineId
    && job.directorDetachedOperation !== true
    && (job.status === 'queued' || job.status === 'running'),
  )
}

export function isDisplayedDirectorJob(
  job: GenerationJob,
  pipelineId: string | null,
  pipeline: { status: string } | null,
): boolean {
  if (!pipelineId || !pipeline || !['running', 'paused'].includes(pipeline.status)) return false
  return isDirectorRenderChild(job, pipelineId, pipeline) || (
    job.id === pipelineId
    && job.directorDetachedOperation !== true
    && ['held', 'queued', 'running'].includes(job.status)
  )
}
