import assert from 'node:assert/strict'
import test from 'node:test'
import { createFreshDirectorDraft, isDisplayedDirectorJob } from './directorJobs.ts'

test('a scheduler Director entry is excluded from Studio while its Director entry is displayed', () => {
  const pipeline = { status: 'running' }
  const jobs = [
    { id: '85d3b928', status: 'running' },
    { id: 'studio01', status: 'running' },
  ]
  const studio = jobs.filter(job => !isDisplayedDirectorJob(job, '85d3b928', pipeline))
  assert.deepEqual(studio.map(job => job.id), ['studio01'])
  assert.equal(studio.length + 1, 2)
  const directorOnly = [jobs[0]].filter(job => !isDisplayedDirectorJob(job, '85d3b928', pipeline))
  assert.equal(directorOnly.length + 1, 1)
  assert.equal(isDisplayedDirectorJob(jobs[0], '85d3b928', { status: 'paused' }), true)
})

test('Director render children share the displayed project, but detached repairs do not', () => {
  const child = { id: 'child001', status: 'running', directorPipelineId: '85d3b928' }
  assert.equal(isDisplayedDirectorJob(child, '85d3b928', { status: 'running' }), true)
  assert.equal(isDisplayedDirectorJob({ ...child, directorDetachedOperation: true },
    '85d3b928', { status: 'running' }), false)
})

test('jobs remain visible when no active Director entry represents them', () => {
  const job = { id: '85d3b928', status: 'running' }
  assert.equal(isDisplayedDirectorJob(job, null, null), false)
  assert.equal(isDisplayedDirectorJob(job, '85d3b928', { status: 'completed' }), false)
  assert.equal(isDisplayedDirectorJob(job, 'another1', { status: 'running' }), false)
  assert.equal(isDisplayedDirectorJob({ ...job, status: 'failed' },
    '85d3b928', { status: 'running' }), false)
})

test('fresh planning keeps edited user inputs but discards generated text and old revision bindings', () => {
  const original = {
    shortFilmPath: 'story',
    directorPlannedClips: [{ label: 'Old generated scene' }],
    directorSceneDescription: 'My revised original brief',
    directorH3References: [{ path: '/uploads/portrait.png', role: 'hero' }],
    directorResolution: '720p',
    directorClipPlans: [{ video_prompt: 'Invented old scene' }],
    directorClipImages: [{ filename: 'old-scene.png' }],
    directorLlmLog: ['old planning'],
    pipelineId: 'running1', pipelinePolling: true,
    directorProjectId: 'old-project', directorSourcePipelineId: 'old-revision',
  }
  const draft = createFreshDirectorDraft(original)
  assert.equal(draft.directorSceneDescription, original.directorSceneDescription)
  assert.deepEqual(draft.directorH3References, original.directorH3References)
  assert.equal(draft.directorResolution, '720p')
  assert.deepEqual(draft.directorClipPlans, [])
  assert.deepEqual(draft.directorClipImages, [])
  assert.deepEqual(draft.directorPlannedClips, [])
  assert.deepEqual(draft.directorLlmLog, [])
  assert.equal(draft.directorSourcePipelineId, null)
  assert.equal(draft.directorProjectId, null)
  assert.equal(draft.pipelineId, null)
  assert.equal(draft.pipelinePolling, false)
  assert.equal(draft.directorStep, 'style')
  assert.equal(original.pipelineId, 'running1')
  assert.equal(original.directorClipPlans[0].video_prompt, 'Invented old scene')
})

test('fresh audio planning retains the song and timing analysis without carrying shot prompts', () => {
  const state = {
    shortFilmPath: 'audio',
    directorAudioPath: '/uploads/song.wav',
    directorAnalysis: { duration: 180 },
    directorPlannedClips: [{ start: 0, end: 5, duration_frames: 120 }],
    directorClipPlans: [{ video_prompt: 'Old shot' }],
    directorSpeakerMappings: [{ name: 'My singer' }],
  }
  const draft = createFreshDirectorDraft(state)
  assert.equal(draft.directorAudioPath, state.directorAudioPath)
  assert.deepEqual(draft.directorAnalysis, state.directorAnalysis)
  assert.deepEqual(draft.directorPlannedClips, state.directorPlannedClips)
  assert.deepEqual(draft.directorSpeakerMappings, state.directorSpeakerMappings)
  assert.deepEqual(draft.directorClipPlans, [])
})
