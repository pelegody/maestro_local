import { useRef, useState, type RefObject } from 'react'
import { Upload, X } from 'lucide-react'
import { useStore } from '../../stores/useStore'
import * as api from '../../api/client'
import { GalleryInput } from '../shared/GalleryInput'
import { smallHeadSize } from '../../lib/smallHead'

type SourceKind = 'source' | 'mask'

const OUTPAINT_SIDES = [
  ['top', 'Top'],
  ['bottom', 'Bottom'],
  ['left', 'Left'],
  ['right', 'Right'],
] as const

export function ImageWorkflowControls() {
  const workflow = useStore(state => state.studioImageWorkflow)
  const sourcePath = useStore(state => state.imageWorkflowSourcePath)
  const sourceUrl = useStore(state => state.imageWorkflowSourceUrl)
  const maskPath = useStore(state => state.imageWorkflowMaskPath)
  const maskUrl = useStore(state => state.imageWorkflowMaskUrl)
  const setSource = useStore(state => state.setImageWorkflowSource)
  const setMask = useStore(state => state.setImageWorkflowMask)
  const padding = useStore(state => state.imageOutpaintPadding)
  const setPadding = useStore(state => state.setImageOutpaintPadding)
  const headSize = useStore(state => smallHeadSize(state.params._small_head_size))
  const setParam = useStore(state => state.setParam)
  const sourceInput = useRef<HTMLInputElement>(null)
  const maskInput = useRef<HTMLInputElement>(null)
  const [uploading, setUploading] = useState<SourceKind | null>(null)
  const [error, setError] = useState<string | null>(null)

  if (workflow === 'generate' || workflow === 'image_edit' || workflow === 'upscale') return null

  const upload = async (kind: SourceKind, file: File) => {
    setUploading(kind)
    setError(null)
    try {
      if (!file.type.startsWith('image/')) throw new Error('Choose an image file.')
      const result = await api.uploadImage(file)
      const item = { file, path: result.path, url: result.url || URL.createObjectURL(file) }
      if (kind === 'source') setSource(item)
      else setMask(item)
    } catch (uploadError) {
      console.error('Image workflow upload failed:', uploadError)
      setError(uploadError instanceof Error ? uploadError.message : `Could not upload the ${kind} image.`)
      return false
    } finally {
      setUploading(null)
    }
  }

  const renderInput = (
    kind: SourceKind,
    path: string,
    url: string,
    inputRef: RefObject<HTMLInputElement | null>,
  ) => {
    const isMask = kind === 'mask'
    const clear = () => isMask ? setMask(null) : setSource(null)
    return (
      <div
        onDragOver={event => {
          if (!isMask && workflow === 'small_head') event.preventDefault()
        }}
        onDrop={event => {
          if (isMask || workflow !== 'small_head') return
          event.preventDefault()
          event.stopPropagation()
          const file = event.dataTransfer.files[0]
          if (file && !uploading) void upload(kind, file)
        }}
      >
        <label className="mb-1.5 block text-[11px] uppercase tracking-wider text-text-muted">
          {isMask ? 'Edit Mask' : 'Source Image'}
        </label>
        {path ? (
          <div className="relative overflow-hidden rounded-lg border border-border bg-bg-tertiary">
            {url && (
              <img
                src={url}
                alt={isMask ? 'Edit mask' : 'Source'}
                className={`max-h-52 w-full object-contain ${isMask ? 'bg-black' : 'bg-bg-primary'}`}
              />
            )}
            <button
              type="button"
              disabled={uploading !== null}
              onClick={clear}
              title={`Remove ${isMask ? 'mask' : 'source'}`}
              className="absolute right-1.5 top-1.5 rounded-full bg-black/65 p-1 text-white/80 transition-colors hover:text-white"
            >
              <X size={13} />
            </button>
          </div>
        ) : (
          <div className="space-y-2">
            <button
              type="button"
              disabled={uploading !== null}
              onClick={() => inputRef.current?.click()}
              className="w-full rounded-lg border-2 border-dashed border-border p-4 text-center transition-colors hover:border-accent-blue/60 hover:bg-bg-hover/30"
            >
              <Upload size={18} className="mx-auto mb-1.5 text-text-muted" />
              <span className="text-[11px] text-text-secondary">
                {uploading === kind ? 'Uploading…' : workflow === 'small_head' && !isMask
                  ? 'Drop a photo here or click to upload'
                  : `Upload ${isMask ? 'a black-and-white mask' : 'an image'}`}
              </span>
            </button>
            <input
              ref={inputRef}
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp"
              className="hidden"
              onChange={event => {
                const file = event.target.files?.[0]
                if (file) void upload(kind, file)
                event.currentTarget.value = ''
              }}
            />
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="space-y-3">
      <GalleryInput kind="image" label="source image" onFile={file => upload('source', file)}
        getImages={() => sourceUrl ? [{url: sourceUrl, name: 'Source image'}] : []}
        disabledReason={uploading ? 'Uploading an image…' : undefined} />
      {renderInput('source', sourcePath, sourceUrl, sourceInput)}

      {workflow === 'small_head' ? (
        <div className="space-y-2 rounded-lg border border-border bg-bg-tertiary p-3">
          <label htmlFor="small-head-size" className="flex items-center justify-between text-[11px] text-text-secondary">
            <span>Head size</span><span>{headSize}% of original</span>
          </label>
          <input id="small-head-size" type="range" min={1} max={99} step={1}
            value={headSize} onChange={event => setParam('_small_head_size', Number(event.target.value))}
            className="w-full" />
          <div className="flex justify-between text-[10px] text-text-muted"><span>Extra tiny</span><span>A little smaller</span></div>
          <p className="text-[10px] leading-snug text-text-muted">
            Uses your selected image-editing model to shrink the head while preserving the same person, body, clothes and background.
            Best with one person and a visible neck and shoulders. Size and likeness are approximate.
            Press Generate below; your edit appears in the gallery.
          </p>
        </div>
      ) : workflow === 'inpaint' ? (
        <>
          {renderInput('mask', maskPath, maskUrl, maskInput)}
          <p className="text-[10px] leading-snug text-text-muted">
            White areas are regenerated from your prompt. Black areas stay unchanged.
          </p>
        </>
      ) : (
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <label className="text-[11px] uppercase tracking-wider text-text-muted">Expand Canvas</label>
            <div className="flex gap-1">
              <button
                type="button"
                onClick={() => {
                  setPadding('top', 0); setPadding('bottom', 0)
                  setPadding('left', 35); setPadding('right', 35)
                }}
                className="rounded border border-border px-1.5 py-1 text-[9px] text-text-secondary hover:text-text-primary"
              >
                Wide
              </button>
              <button
                type="button"
                onClick={() => {
                  setPadding('top', 35); setPadding('bottom', 35)
                  setPadding('left', 0); setPadding('right', 0)
                }}
                className="rounded border border-border px-1.5 py-1 text-[9px] text-text-secondary hover:text-text-primary"
              >
                Tall
              </button>
              <button
                type="button"
                onClick={() => OUTPAINT_SIDES.forEach(([side]) => setPadding(side, 25))}
                className="rounded border border-border px-1.5 py-1 text-[9px] text-text-secondary hover:text-text-primary"
              >
                All
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-2 rounded-lg border border-border bg-bg-tertiary p-2.5">
            {OUTPAINT_SIDES.map(([side, label]) => (
              <label key={side} className="space-y-1">
                <span className="flex justify-between text-[10px] text-text-secondary">
                  <span>{label}</span><span>{padding[side]}%</span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={padding[side]}
                  onChange={event => setPadding(side, Number(event.target.value))}
                  className="w-full"
                />
              </label>
            ))}
          </div>
          <p className="text-[10px] leading-snug text-text-muted">
            The source stays protected while the model creates the new surrounding area.
          </p>
        </div>
      )}

      {error && (
        <div className="rounded border border-red-500/20 bg-red-500/10 px-2 py-1.5 text-[10px] text-red-400">
          {error}
        </div>
      )}
    </div>
  )
}
