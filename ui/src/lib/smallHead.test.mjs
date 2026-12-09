import assert from 'node:assert/strict'
import test from 'node:test'
import { smallHeadParams, smallHeadSize } from './smallHead.ts'

test('small-head edits condition on the source photo and request preserved identity', () => {
  const params = smallHeadParams('/uploads/portrait.png', 35)
  assert.deepEqual(params.image_refs, ['/uploads/portrait.png'])
  assert.equal(params.video_prompt_type, 'KI')
  assert.match(params.prompt, /35%/)
  assert.match(params.prompt, /65% reduction in BOTH dimensions/)
  assert.match(params.prompt, /exact same recognizable person/)
  assert.equal(params.image_mode, 1)
  assert.equal(params.video_length, 1)
  assert.equal(params._small_head_source, '/uploads/portrait.png')
})

test('saved head sizes are bounded and invalid preferences reset to the default', () => {
  assert.equal(smallHeadSize(undefined), 45)
  assert.equal(smallHeadSize(NaN), 45)
  assert.equal(smallHeadSize(0), 1)
  assert.equal(smallHeadSize(1), 1)
  assert.equal(smallHeadSize(99), 99)
  assert.equal(smallHeadSize(100), 99)
  assert.equal(smallHeadSize(42), 42)
  assert.equal(smallHeadSize(12.7), 13)
})

test('missing photos cannot turn into unconditioned text-to-image jobs', () => {
  assert.throws(() => smallHeadParams('', 45), /Add a source photo/)
})

test('model-native reference modes and sampling settings are preserved', () => {
  const settings = { num_inference_steps: 40, guidance_scale: 4 }
  const params = { ...settings, ...smallHeadParams('/uploads/photo.png', 45, 'I') }
  assert.equal(params.video_prompt_type, 'I')
  assert.equal(params.num_inference_steps, 40)
  assert.equal(params.guidance_scale, 4)
})

test('head size means a target scale, not the amount removed', () => {
  const small = smallHeadParams('/uploads/photo.png', 1)
  const subtle = smallHeadParams('/uploads/photo.png', 99)
  assert.match(small.prompt, /to 1% of its CURRENT width and 1% of its CURRENT height/)
  assert.match(small.prompt, /99% reduction in BOTH dimensions/)
  assert.match(subtle.prompt, /to 99% of its CURRENT width and 99% of its CURRENT height/)
  assert.match(subtle.prompt, /1% reduction in BOTH dimensions/)
})
