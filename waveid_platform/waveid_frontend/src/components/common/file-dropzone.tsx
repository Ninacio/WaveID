import { useRef, useState } from "react"
import { X } from "lucide-react"
import { toast } from "sonner"

import { audioLevel } from "@/lib/audio"
import { BRASS, figureFor, groundFor, HOUSE_FIGURE } from "@/lib/chladni"
import { formatBytes } from "@/lib/format"
import { cn } from "@/lib/utils"
import { Plate } from "@/components/lab/plate"
import { Button } from "@/components/ui/button"

const ACCEPTED = [".wav", ".mp3", ".au"]

export function isAudioFile(file: File): boolean {
  return ACCEPTED.some((extension) => file.name.toLowerCase().endsWith(extension))
}

/** The plate you drop a clip onto. The sand jumps while a file hangs over it, and
 * settles into a figure once one lands. */
export function FileDropzone({
  file,
  onFile,
  disabled,
  title = "Drop a clip here",
  hint = "WAV, MP3 or AU, up to 150 MB and 60 minutes",
  playing = false,
  onOver,
  className,
  children,
}: {
  file: File | null
  onFile: (file: File | null) => void
  disabled?: boolean
  title?: string
  hint?: string
  /** Whether the picked file is playing, so the sand can move to it. */
  playing?: boolean
  /** Told when a file starts and stops hanging over it. */
  onOver?: (over: boolean) => void
  className?: string
  /** Lies here instead of a plate of its own, on a page that has its own sand. */
  children?: React.ReactNode
}) {
  const input = useRef<HTMLInputElement>(null)
  const pressed = useRef({ x: 0, y: 0 })
  const [over, show] = useState(false)
  const setOver = (now: boolean) => {
    show(now)
    onOver?.(now)
  }

  const pick = (picked: File | undefined) => {
    if (!picked) return
    if (isAudioFile(picked)) onFile(picked)
    else toast.error("WaveID can't read that file. Use a WAV, MP3 or AU.")
  }

  const controls = (
    <>
      <input
        ref={input}
        type="file"
        accept={ACCEPTED.join(",")}
        className="hidden"
        onChange={(event) => {
          pick(event.target.files?.[0])
          // So picking the same file again still counts as a change.
          event.target.value = ""
        }}
        disabled={disabled}
      />
      <div
        className="relative m-3 flex w-full items-center justify-between gap-3 rounded-lg p-3 pl-5"
        style={{ backgroundColor: "inherit" }}
      >
        <div data-clear className="min-w-0">
          <p
            key={file?.name ?? title}
            className={cn("swap-in text-xl font-semibold", file && "truncate")}
          >
            {over ? "Let go" : (file?.name ?? title)}
          </p>
          <p className="text-sm">{file ? formatBytes(file.size) : hint}</p>
        </div>
        {file ? (
          <Button
            variant="ghost"
            size="icon"
            className="hover:bg-black/10 focus-visible:outline-current"
            onClick={() => onFile(null)}
            disabled={disabled}
            aria-label="Remove file"
          >
            <X />
          </Button>
        ) : (
          <Button
            className={cn(
              !children && "bg-ink text-white hover:bg-ink/85 focus-visible:outline-ink"
            )}
            onClick={() => input.current?.click()}
            disabled={disabled}
          >
            Choose a file
          </Button>
        )}
      </div>
    </>
  )

  return (
    <div
      onPointerDown={(event) => {
        pressed.current = { x: event.clientX, y: event.clientY }
      }}
      onClick={(event) => {
        // A drag through the sand is not a click.
        const { x, y } = pressed.current
        const still = Math.hypot(event.clientX - x, event.clientY - y) < 6
        const onControl = (event.target as HTMLElement).closest("button, input")
        if (still && !onControl && !file && !disabled) input.current?.click()
      }}
      onDragOver={(event) => {
        event.preventDefault()
        if (!disabled) setOver(true)
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false)
      }}
      onDrop={(event) => {
        event.preventDefault()
        setOver(false)
        if (!disabled) pick(event.dataTransfer.files[0])
      }}
    >
      {children ? (
        <div
          className={cn(
            "rounded-xl border-2 border-dashed border-input transition-[border-color,scale] duration-300",
            !file && !disabled && "cursor-pointer hover:border-current",
            over && "scale-[1.015] border-current",
            className
          )}
        >
          {children}
          {controls}
        </div>
      ) : (
        <Plate
          figure={file ? figureFor(file.name) : HOUSE_FIGURE}
          ground={file ? groundFor(file.name) : BRASS}
          grains={7000}
          agitation={disabled || over ? 1 : 0}
          level={audioLevel}
          playing={playing}
          className={cn(
            "flex min-h-80 items-end rounded-xl transition-[background-color,scale] duration-300",
            !file && !disabled && "cursor-pointer",
            over && "scale-[1.015]",
            className
          )}
        >
          {controls}
        </Plate>
      )}
    </div>
  )
}
