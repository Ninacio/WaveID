import { useEffect, useRef, useState } from "react"
import { Mic, X } from "lucide-react"
import { toast } from "sonner"

import type { QueryResponse } from "@/lib/api"
import { audioLevel } from "@/lib/audio"
import { BRASS, figureFor, groundFor, HOUSE_FIGURE } from "@/lib/chladni"
import { ACCEPTED, formatBytes } from "@/lib/format"
import { LEAST, MOST } from "@/lib/microphone"
import { SET_SECONDS } from "@/lib/scan-length"
import { useMicrophone } from "@/lib/use-microphone"
import { cn } from "@/lib/utils"
import { formatTime } from "@/lib/verdict"
import { Plate } from "@/components/lab/plate"
import { Segmented } from "@/components/lab/segmented"
import { Button } from "@/components/ui/button"

export function isAudioFile(file: File): boolean {
  return ACCEPTED.some((extension) => file.name.toLowerCase().endsWith(extension))
}

/** The plate you drop a clip onto. The sand jumps while a file hangs over it, and
 * settles into a figure once one lands. It can also listen, and then dances to the room. */
export function FileDropzone({
  file,
  onFile,
  onHeard,
  disabled,
  title = "Drop a clip here",
  hint = "WAV, MP3, M4A or AU, up to 150 MB and 60 minutes",
  playing = false,
  onOver,
  className,
  children,
}: {
  file: File | null
  onFile: (file: File | null) => void
  /** Offers to listen through the microphone, and is given what it heard, with the answer if
   * there already is a sure one. */
  onHeard?: (clip: File, result?: QueryResponse) => void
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

  const microphone = useMicrophone((clip, result) => onHeard?.(clip, result))
  const { state, seconds, silent, unsure, problem, elsewhere, listenFor } = microphone
  const busy = disabled || state !== "off"
  const enough = seconds >= LEAST
  // The button that was pressed is gone, so the keyboard goes to the one in its place.
  const done = useRef<HTMLButtonElement>(null)
  const listen = useRef<HTMLButtonElement>(null)
  const before = useRef(state)
  useEffect(() => {
    if (before.current === state) return
    before.current = state
    if (state === "off") listen.current?.focus()
    else done.current?.focus()
  }, [state])

  const pick = (picked: File | undefined) => {
    if (!picked) return
    if (isAudioFile(picked)) onFile(picked)
    else toast.error("WaveID can't read that file. Use a WAV, MP3, M4A or AU.")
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
        disabled={busy}
      />
      <div
        className={cn(
          "relative m-3 flex w-full items-center justify-between gap-3 rounded-lg p-3 pl-5",
          onHeard && !file && "flex-wrap"
        )}
        style={{ backgroundColor: "inherit" }}
      >
        {state !== "off" ? (
          <div data-clear className="min-w-0 flex-1 basis-56">
            <p className="text-xl font-semibold tabular-nums">
              <span role="status">
                {state === "asking" ? "Waiting for the microphone" : "Listening"}
              </span>
              {state === "listening" && ` ${formatTime(seconds)}`}
            </p>
            <p className="text-sm" role="status">
              {state === "asking"
                ? "Allow it if your browser asks."
                : silent
                  ? "Nothing is coming through. Check the microphone."
                  : listenFor === "song"
                    ? unsure
                      ? "Not sure yet. It stops after a minute."
                      : "It stops by itself once it's sure of the song."
                    : seconds < SET_SECONDS
                      ? `Keep going for at least ${SET_SECONDS} seconds.`
                      : `Enough to find songs. You can keep going for up to ${MOST / 60} minutes.`}
            </p>
          </div>
        ) : (
          <div data-clear className={cn("min-w-0", onHeard && !file && "flex-1 basis-56")}>
            <p
              key={file?.name ?? title}
              className={cn("swap-in text-xl font-semibold", file && "truncate")}
            >
              {over ? "Let go" : (file?.name ?? title)}
            </p>
            <p className="text-sm" role={problem && !file ? "alert" : undefined}>
              {file ? formatBytes(file.size) : (problem ?? hint)}
            </p>
          </div>
        )}
        {state !== "off" ? (
          <div className="flex flex-wrap items-center gap-2">
            <Segmented
              label="What to listen for"
              value={listenFor}
              onChange={microphone.listenTo}
              options={[
                { value: "song", label: "One song" },
                { value: "set", label: "DJ set" },
              ]}
            />
            <div className="flex items-center gap-2">
              {/* Not disabled at first: it holds the keyboard's place. */}
              <Button
                ref={done}
                className="bg-ink text-white hover:bg-ink/85 focus-visible:outline-ink aria-disabled:opacity-45"
                aria-disabled={!enough}
                onClick={() => enough && microphone.finish()}
              >
                Find songs
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className="hover:bg-black/10 focus-visible:outline-current"
                onClick={microphone.cancel}
                aria-label="Stop listening"
              >
                <X />
              </Button>
            </div>
          </div>
        ) : file ? (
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
          <div className="flex flex-wrap items-center gap-2">
            {elsewhere ? (
              <Button
                asChild
                variant="ghost"
                className="border border-current hover:bg-black/10 focus-visible:outline-current"
              >
                <a href={elsewhere}>
                  <Mic />
                  Open the secure page
                </a>
              </Button>
            ) : (
              onHeard && (
                <Button
                  ref={listen}
                  variant="ghost"
                  className="border border-current hover:bg-black/10 focus-visible:outline-current"
                  onClick={() => void microphone.start()}
                  disabled={disabled}
                >
                  <Mic />
                  Listen
                </Button>
              )
            )}
            <Button
              className={cn(
                !children && "bg-ink text-white hover:bg-ink/85 focus-visible:outline-ink"
              )}
              onClick={() => input.current?.click()}
              disabled={disabled}
            >
              Choose a file
            </Button>
          </div>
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
        const onControl = (event.target as HTMLElement).closest("a, button, input")
        if (still && !onControl && !file && !busy) input.current?.click()
      }}
      onDragOver={(event) => {
        event.preventDefault()
        if (!busy) setOver(true)
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false)
      }}
      onDrop={(event) => {
        event.preventDefault()
        setOver(false)
        if (!busy) pick(event.dataTransfer.files[0])
      }}
    >
      {children ? (
        <div
          className={cn(
            "rounded-xl border-2 border-dashed border-input transition-[border-color,scale] duration-300",
            !file && !busy && "cursor-pointer hover:border-current",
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
          level={microphone.level ?? audioLevel}
          playing={playing || state === "listening"}
          className={cn(
            "flex min-h-80 items-end rounded-xl transition-[background-color,scale] duration-300",
            !file && !busy && "cursor-pointer",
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
