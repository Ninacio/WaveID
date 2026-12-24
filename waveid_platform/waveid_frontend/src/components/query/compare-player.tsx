import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Loader2, Play, Square } from "lucide-react"

import { getTrackAudioUrl, type QueryMatch } from "@/lib/api"
import {
  audioContext,
  loadClip,
  loadStretch,
  type Lane,
  type PlayTarget,
} from "@/lib/compare-audio"
import { formatTime, trackOffset } from "@/lib/verdict"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

type Span = [start: number, end: number]

function LaneRow({
  name,
  detail,
  lane,
  duration,
  spans,
  tone,
  dimmed,
  onSeek,
  playhead,
}: {
  name: string
  detail: string
  lane: Lane | null
  duration: number
  spans: Span[]
  tone: string
  dimmed: boolean
  onSeek: (fraction: number) => void
  playhead: (element: HTMLSpanElement | null) => void
}) {
  return (
    <div className="grid items-center gap-x-4 gap-y-1.5 sm:grid-cols-[9.5rem_minmax(0,1fr)]">
      <div className="flex items-baseline justify-between gap-2 sm:block">
        <div className="text-sm font-medium">{name}</div>
        <div className="font-mono text-xs text-muted-foreground">{detail}</div>
      </div>
      <div
        className={cn(
          "relative h-16 transition-opacity",
          lane && "cursor-pointer",
          dimmed && "opacity-35"
        )}
        onClick={(event) => {
          if (!lane) return
          const box = event.currentTarget.getBoundingClientRect()
          onSeek((event.clientX - box.left) / box.width)
        }}
      >
        {lane ? (
          <svg
            viewBox={`0 0 ${lane.peaks.length} 64`}
            preserveAspectRatio="none"
            className="h-full w-full"
            aria-hidden="true"
          >
            {lane.peaks.map((peak, i) => {
              const time = ((i + 0.5) / lane.peaks.length) * duration
              const on = spans.some(([start, end]) => time >= start && time < end)
              const height = Math.max(2, peak * 60)
              return (
                <rect
                  key={i}
                  x={i + 0.2}
                  y={(64 - height) / 2}
                  width={0.6}
                  height={height}
                  className={cn("fill-current", on ? tone : "text-muted-foreground/40")}
                />
              )
            })}
          </svg>
        ) : (
          <div className="h-full animate-pulse rounded bg-muted motion-reduce:animate-none" />
        )}
        <span
          ref={playhead}
          className="pointer-events-none absolute inset-y-0 w-px bg-foreground opacity-0"
        />
      </div>
    </div>
  )
}

export function ComparePlayer({
  file,
  match,
  tone,
  legend,
}: {
  file: File
  match: QueryMatch
  tone: string
  legend: string
}) {
  const offset = trackOffset(match)
  const start = offset ?? 0
  // Track seconds per clip second, so an altered clip and the track stay in step.
  const rate = match.position?.rate ?? 1
  const [clip, setClip] = useState<Lane | null>(null)
  const [reference, setReference] = useState<Lane | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [playing, setPlaying] = useState<PlayTarget | null>(null)

  const sources = useRef<AudioBufferSourceNode[]>([])
  const frame = useRef(0)
  const heads = useRef<(HTMLSpanElement | null)[]>([null, null])

  const stop = useCallback(() => {
    cancelAnimationFrame(frame.current)
    for (const source of sources.current) {
      source.onended = null
      source.stop()
    }
    sources.current = []
    for (const head of heads.current) if (head) head.style.opacity = "0"
    setPlaying(null)
  }, [])

  useEffect(() => {
    const abort = new AbortController()
    const load = async () => {
      setClip(null)
      setReference(null)
      setError(null)
      try {
        const loaded = await loadClip(file)
        if (abort.signal.aborted) return
        setClip(loaded)
        const stretch = await loadStretch(
          getTrackAudioUrl(match.track_id),
          start,
          loaded.buffer.duration * rate,
          abort.signal
        )
        if (!abort.signal.aborted) setReference(stretch)
      } catch {
        if (!abort.signal.aborted) {
          setError("Your browser can't play one of these files, so there is no preview.")
        }
      }
    }
    void load()
    return () => {
      abort.abort()
      stop()
    }
  }, [file, match.track_id, start, rate, stop])

  const duration = clip?.buffer.duration ?? 0

  /** `from` is a share of the clip, 0 to 1. */
  const play = async (target: PlayTarget, from = 0) => {
    stop()
    if (!clip || !reference) return
    const context = audioContext()
    await context.resume()
    // A second press can land while the browser is still waking the audio up.
    if (sources.current.length) return
    const lanes =
      target === "both" ? [clip, reference] : [target === "clip" ? clip : reference]
    const begin = context.currentTime + 0.05
    // On its own the reference plays at its normal speed.
    const length = target === "reference" ? duration * rate : duration
    sources.current = lanes.map((lane) => {
      const source = context.createBufferSource()
      const gain = context.createGain()
      gain.gain.value = lanes.length > 1 ? 0.6 : 1
      source.buffer = lane.buffer
      source.connect(gain).connect(context.destination)
      if (target === "both" && lane === reference) source.playbackRate.value = rate
      source.start(begin, from * lane.buffer.duration)
      return source
    })
    sources.current[0].onended = stop
    setPlaying(target)

    const tick = () => {
      const at = from + Math.max(0, context.currentTime - begin) / length
      heads.current.forEach((head, i) => {
        if (!head) return
        const active = target === "both" || (target === "clip") === (i === 0)
        head.style.opacity = active ? "1" : "0"
        head.style.left = `${Math.min(1, at) * 100}%`
      })
      frame.current = requestAnimationFrame(tick)
    }
    tick()
  }

  const { clipSpans, referenceSpans } = useMemo(
    () => ({
      clipSpans: match.segments.map((s): Span => [s.query_start, s.query_end]),
      referenceSpans: match.segments.map(
        (s): Span => [s.ref_start - start, s.ref_end - start]
      ),
    }),
    [match.segments, start]
  )

  const ready = Boolean(clip && reference)
  const controls: { target: PlayTarget; label: string }[] = [
    { target: "both", label: "Play both together" },
    { target: "clip", label: "Your clip only" },
    { target: "reference", label: "Reference only" },
  ]
  const headRef = (i: number) => (element: HTMLSpanElement | null) => {
    heads.current[i] = element
  }

  return (
    <section
      aria-label="Listen and compare"
      className="space-y-4 rounded-lg border border-border bg-card p-4 sm:p-6"
    >
      {error ? (
        <p className="text-sm text-muted-foreground">{error}</p>
      ) : (
        <>
          <LaneRow
            name="Your clip"
            detail={clip ? `0:00 to ${formatTime(duration)}` : "Loading"}
            lane={clip}
            duration={duration}
            spans={clipSpans}
            tone={tone}
            dimmed={playing === "reference"}
            onSeek={(f) => void play(playing ?? "both", f)}
            playhead={headRef(0)}
          />
          <LaneRow
            name="Reference"
            detail={
              match.position
                ? `${formatTime(start)} to ${formatTime(start + duration * rate)}`
                : offset === null
                  ? "from the start"
                  : `similar part, ${formatTime(start)}`
            }
            lane={reference}
            duration={duration * rate}
            spans={referenceSpans}
            tone={tone}
            dimmed={playing === "clip"}
            onSeek={(f) => void play(playing ?? "both", f)}
            playhead={headRef(1)}
          />
          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            {controls.map(({ target, label }) => (
              <Button
                key={target}
                variant={target === "both" ? "default" : "outline"}
                size="lg"
                disabled={!ready}
                aria-pressed={playing === target}
                onClick={() => (playing === target ? stop() : void play(target))}
              >
                {!ready && target === "both" ? (
                  <Loader2 className="animate-spin" />
                ) : playing === target ? (
                  <Square className="fill-current" />
                ) : (
                  target === "both" && <Play className="fill-current" />
                )}
                {playing === target ? "Stop" : label}
              </Button>
            ))}
            {match.segments.length > 0 && (
              <span className="text-sm text-muted-foreground">
                {legend}: where they line up
              </span>
            )}
          </div>
          {Math.abs(rate - 1) >= 0.02 && (
            <p className="text-sm text-muted-foreground">
              Your clip is about {Math.round(Math.abs(rate - 1) * 100)}%{" "}
              {rate > 1 ? "faster" : "slower"} than the track, so &ldquo;Play both
              together&rdquo; adjusts the track to keep them in step.
            </p>
          )}
        </>
      )}
    </section>
  )
}
