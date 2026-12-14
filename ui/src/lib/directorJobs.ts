import type { GenerationJob, PlannedClip, ShortFilmPath } from '../types'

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

export function createFreshDirectorDraft<T extends {
  shortFilmPath: ShortFilmPath | null
  directorPlannedClips: PlannedClip[]
}>(state: T) {
  return {
    ...state,
    sidebarMode: 'director' as const,
    directorStep: 'style' as const,
    directorPlannedClips: state.shortFilmPath === 'story' ? [] : state.directorPlannedClips,
    directorClipPlans: [],
    directorClipImages: [],
    directorImageGenProgress: null,
    directorLlmLog: [],
    directorLoading: false,
    directorLoadingMessage: null,
    directorError: null,
    directorQueueLoading: false,
    directorSourcePipelineId: null,
    directorProjectId: null,
    directorQueueEditingEntryId: null,
    pipelineId: null,
    pipelineStatus: null,
    pipelinePolling: false,
    llmStreamText: '',
    llmStreamDone: false,
  }
}
