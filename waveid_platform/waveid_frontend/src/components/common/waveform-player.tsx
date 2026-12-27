import { useEffect, useRef, useState } from "react"
import WaveSurfer from "wavesurfer.js"
import { Loader2, Pause, Play } from "lucide-react"

import { audioContext, audioOutput } from "@/lib/audio"
import { onlySide } from "@/lib/both-ears"
import { jumpExactly } from "@/lib/exact-jumps"
import { formatDuration } from "@/lib/format"
import { useTheme } from "@/components/theme/theme-provider"
import { Button } from "@/components/ui/button"

function themeColors() {
  const style = getComputedStyle(document.documentElement)
  const color = (name: string) => style.getPropertyValue(name).trim()
  return {
    waveColor: color("--input"),
    progressColor: color("--primary"),
    cursorColor: color("--foreground"),
  }
}

/** All of it is needed to draw it. */
async function download(src: string, signal: AbortSignal): Promise<File> {
  const response = await fetch(src, { signal })
  if (!response.ok) throw new Error("Could not load audio.")
  const sound = await response.blob()
  const kind = sound.type.includes("wav") ? ".wav" : sound.type.includes("mp4") ? ".m4a" : ""
  return new File([sound], `track${kind}`, { type: sound.type })
}

export function WaveformPlayer({
  file,
  src,
  height = 64,
  onPlaying,
}: {
  file?: File
  src?: string
  height?: number
  /** Told whenever sound starts or stops. */
  onPlaying?: (playing: boolean) => void
}) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const wsRef = useRef<WaveSurfer | null>(null)
  const [playing, setPlaying] = useState(false)
  const [current, setCurrent] = useState(0)
  const [duration, setDuration] = useState(0)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (!containerRef.current || (!file && !src)) return

    let objectUrl: string | null = null
    let release: (() => void) | null = null
    const closed = new AbortController()

    setLoading(true)
    setError(null)

    const ws = WaveSurfer.create({
      container: containerRef.current,
      height,
      ...themeColors(),
      barWidth: 3,
      barGap: 2,
      barRadius: 3,
    })
    wsRef.current = ws
    // Through the shared output, so the plates can move to it.
    const player = audioContext().createMediaElementSource(ws.getMediaElement())
    player.connect(audioOutput())

    ws.on("ready", () => {
      const sound = ws.getDecodedData()
      const side = sound && onlySide(sound)
      if (side !== null) {
        // One channel on its own plays in both ears.
        const sides = audioContext().createChannelSplitter(2)
        player.disconnect()
        player.connect(sides).connect(audioOutput(), side)
      }
      setDuration(ws.getDuration())
      setLoading(false)
    })
    ws.on("error", () => {
      setError("Could not load audio.")
      setLoading(false)
    })
    ws.on("audioprocess", (t) => setCurrent(t))
    ws.on("interaction", () => setCurrent(ws.getCurrentTime()))
    ws.on("play", () => setPlaying(true))
    ws.on("pause", () => setPlaying(false))
    ws.on("finish", () => setPlaying(false))

    const open = async () => {
      const sound = file ?? (await download(src!, closed.signal))
      if (closed.signal.aborted) return
      release = jumpExactly(ws.getMediaElement() as HTMLAudioElement, sound)
      objectUrl = URL.createObjectURL(sound)
      await ws.load(objectUrl)
    }
    open().catch(() => {
      if (closed.signal.aborted) return
      setError("Could not load audio.")
      setLoading(false)
    })

    return () => {
      closed.abort()
      ws.destroy()
      release?.()
      wsRef.current = null
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [file, src, height])

  useEffect(() => {
    onPlaying?.(playing)
    return () => onPlaying?.(false)
  }, [playing, onPlaying])

  const { theme } = useTheme()
  useEffect(() => {
    wsRef.current?.setOptions(themeColors())
  }, [theme])

  const toggle = async () => {
    await audioContext().resume()
    await wsRef.current?.playPause()
  }

  return (
    <div className="flex items-center gap-4 rounded-xl bg-card p-3 pr-5">
      <Button
        type="button"
        size="icon"
        className="size-12"
        onClick={() => void toggle()}
        disabled={loading || Boolean(error)}
        aria-label={playing ? "Pause" : "Play"}
      >
        {loading ? (
          <Loader2 className="animate-spin" />
        ) : playing ? (
          <Pause className="fill-current" />
        ) : (
          <Play className="translate-x-px fill-current" />
        )}
      </Button>
      <div className="min-w-0 flex-1">
        <div ref={containerRef} />
        {error && <p className="mt-1 text-sm text-destructive">{error}</p>}
      </div>
      <span className="shrink-0 text-sm text-muted-foreground">
        {formatDuration(current)} / {formatDuration(duration)}
      </span>
    </div>
  )
}
