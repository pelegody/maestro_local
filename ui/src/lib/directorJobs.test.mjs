import assert from 'node:assert/strict'
import test from 'node:test'
import { isDisplayedDirectorJob } from './directorJobs.ts'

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
