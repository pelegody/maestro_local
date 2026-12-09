import type { GenerateParams } from '../types'

export function smallHeadSize(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value)
    ? Math.max(1, Math.min(99, Math.round(value)))
    : 45
}

export function smallHeadParams(source: string, size: unknown, referenceType: 'I' | 'KI' = 'KI'): Partial<GenerateParams> {
  if (!source) throw new Error('Add a source photo for Small Head Maker.')
  const percent = smallHeadSize(size)
  return {
    prompt: `Shrink only the person's entire head in the supplied image to ${percent}% of its CURRENT width and ${percent}% of its CURRENT height, in ONE edit. This means a ${100 - percent}% reduction in BOTH dimensions, not a ${percent}% reduction. The complete head silhouette must visibly shrink relative to the unchanged shoulders and torso. Scale the skull, face, hair, ears and any headwear together as one unit; do not merely make facial features smaller inside an unchanged head. Preserve the exact same recognizable person, expression, hairstyle, gaze and head angle at the new smaller scale. Anchor the resized head at the original neck-to-chin junction. Blend and taper the upper neck naturally without stretching or lengthening it. Fill the space vacated by the larger head with the surrounding background. Leave the body, shoulder width, hands, clothes, pose and all other people unchanged. Keep the same image dimensions, crop, camera distance, lighting and original photographic or illustration style. The required change is head SIZE, not a new face, a new portrait, a smaller whole person, a zoom-out or a different composition. Deliver the requested smaller head in this single result; do not return the original head size.`,
    video_prompt_type: referenceType,
    image_refs: [source],
    remove_background_images_ref: 0,
    image_mode: 1,
    video_length: 1,
    _small_head_size: percent,
    _small_head_source: source,
  }
}
