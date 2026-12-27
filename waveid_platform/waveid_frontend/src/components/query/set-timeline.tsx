import { useEffect, useMemo, useRef, useState } from "react"
import { motion, useReducedMotion } from "framer-motion"
import { Pause, Play, SkipBack, SkipForward } from "lucide-react"

import type { MixResponse, MixSection } from "@/lib/api"
import { groundFor } from "@/lib/chladni"
import type { SetPlayer } from "@/lib/set-player"
import { useSongNames } from "@/lib/songs"
import { gaps, isPlayingAt, sectionKeys } from "@/lib/tracklist"
import { formatTime } from "@/lib/verdict"
import { Print } from "@/components/lab/print"
import { Button } from "@/components/ui/button"

/** Seconds between the times under the bar, whichever keeps them apart on a phone. */
const STEPS = [5, 10, 15, 30, 60, 120, 300, 600, 900]
/** Seconds an arrow key moves. */
const NUDGE = 5
/** Songs that cross for less than this are drawn after one another. */
const CROSSING = 2

/** Songs playing under another one go on a line of their own. */
function inRows(sections: MixSection[]): MixSection[][] {
  const rows: MixSection[][] = []
  for (const section of sections) {
    const row = rows.find((r) => section.query_start >= r[r.length - 1].query_end - CROSSING)
    if (row) row.push(section)
    else rows.push([section])
  }
  return rows
}

/** The bars of the whole clip, 100 tall, as one path. */
function drawing(outline: number[]): string {
  return outline
    .map((loud, i) => {
      const height = Math.max(3, loud ** 1.6 * 100)
      return `M${i + 0.18} ${(100 - height) / 2}h.64v${height}h-.64z`
    })
    .join("")
}

function Wave({ path, from, to }: { path: string; from: number; to: number }) {
  return (
    <svg
      viewBox={`${from} 0 ${Math.max(0.01, to - from)} 100`}
      preserveAspectRatio="none"
      className="h-full w-full"
    >
      <path d={path} fill="currentColor" />
    </svg>
  )
}

/** The whole clip as one bar: a block for each song, in its own colours. Press it anywhere to
 * play the clip from there. The list under it says the same in words. */
export function SetTimeline({
  mix,
  player,
  playable,
  children,
}: {
  mix: MixResponse
  player: SetPlayer
  /** Whether the clip is still there to play. */
  playable: boolean
  children?: React.ReactNode
}) {
  const { query_duration: duration, sections, heard, done, outline } = mix
  const nameSong = useSongNames()
  const reduced = useReducedMotion()
  const { playing, time, now } = player
  const canPlay = playable && !player.failed
  const [aim, setAim] = useState<number | null>(null)
  const head = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    let frame = 0
    const place = () => {
      const at = playing ? now() : time
      if (head.current) head.current.style.left = `${Math.min(1, at / duration) * 100}%`
      if (playing) frame = requestAnimationFrame(place)
    }
    place()
    return () => cancelAnimationFrame(frame)
  }, [playing, time, now, duration])

  const rows = useMemo(() => inRows(sections), [sections])
  const keys = useMemo(() => sectionKeys(sections), [sections])
  const bars = outline?.length ?? 0
  const path = useMemo(() => (outline?.length ? drawing(outline) : ""), [outline])
  const percent = (seconds: number) => `${(seconds / duration) * 100}%`

  const heardAt = (at: number) => {
    const names = sections
      .filter((s) => isPlayingAt(s, at))
      .map((s) => nameSong(s.track_id, s.filename).name)
    if (names.length) return names.join(" and ")
    return done || at < heard ? "No song found" : "Not checked"
  }
  const step = STEPS.find((s) => duration / s <= 5) ?? 1200
  const ticks = Array.from({ length: Math.ceil(duration / step) }, (_, i) => i * step).filter(
    (tick) => tick < duration * 0.95
  )
  const nextSong = sections.find((s) => s.query_start > time + 0.5)
  const lastSong = sections.findLast((s) => s.query_start < time - 2)

  return (
    <div className="mt-4">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
        {canPlay && (
          <div className="flex items-center gap-1">
            <Button
              size="icon"
              className="size-11"
              aria-label={playing ? "Pause your clip" : "Play your clip"}
              onClick={() => (playing ? player.pause() : void player.play())}
            >
              {playing ? (
                <Pause className="fill-current" />
              ) : (
                <Play className="translate-x-px fill-current" />
              )}
            </Button>
            <Button
              variant="ghost"
              size="icon"
              aria-label="Previous song"
              disabled={!lastSong}
              onClick={() => lastSong && void player.play(lastSong.query_start)}
            >
              <SkipBack className="fill-current" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              aria-label="Next song"
              disabled={!nextSong}
              onClick={() => nextSong && void player.play(nextSong.query_start)}
            >
              <SkipForward className="fill-current" />
            </Button>
          </div>
        )}
        {canPlay && (
          <div className="min-w-0 flex-1 basis-40">
            <div className="truncate font-semibold">
              {playing || time > 0 ? heardAt(time) : "Press the bar to play from there"}
            </div>
            <div className="text-sm text-muted-foreground tabular-nums">
              {formatTime(time)} of {formatTime(duration)}
            </div>
          </div>
        )}
        <div className="ml-auto flex flex-wrap gap-2">{children}</div>
      </div>

      <div className="relative mt-4">
        <div className="space-y-1 overflow-hidden rounded-md" aria-hidden="true">
          {rows.map((row, line) => (
            <div key={line} className={line ? "relative h-9" : "relative h-24 bg-muted"}>
              {line === 0 && path && (
                <div className="absolute inset-0 pt-9 pb-1.5 text-muted-foreground/35">
                  <Wave path={path} from={0} to={bars} />
                </div>
              )}
              {line === 0 &&
                gaps(sections, heard).map(({ start, end }) => (
                  <div
                    key={start}
                    className="@container absolute inset-y-0"
                    style={{ left: percent(start), width: percent(end - start) }}
                  >
                    <span className="hidden truncate px-2 text-sm leading-9 text-muted-foreground @min-[7rem]:block">
                      No song found
                    </span>
                  </div>
                ))}
              {row.map((section, i) => {
                const { track_id: id, query_start: from } = section
                // Up to the next one, so that a short crossing isn't drawn twice.
                const to = Math.min(section.query_end, row[i + 1]?.query_start ?? Infinity)
                const ground = groundFor(id)
                return (
                  <motion.div
                    key={keys.get(section)}
                    data-block={keys.get(section)}
                    initial={reduced ? false : { scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
                    className="@container absolute inset-y-0 flex origin-left flex-col overflow-hidden border-r-2 border-card"
                    style={{
                      left: percent(from),
                      width: percent(to - from),
                      backgroundColor: ground.plate,
                      color: ground.sand,
                    }}
                  >
                    {/* A figure where there is no room for the name. */}
                    <span className="flex h-9 shrink-0 items-center gap-1.5 px-1.5 text-sm font-semibold">
                      <Print id={id} resolution={48} className="hidden w-6 @min-[2.25rem]:block" />
                      <span className="hidden truncate @min-[7rem]:block">
                        {nameSong(id, section.filename).name}
                      </span>
                    </span>
                    {line === 0 && path && (
                      <span className="min-h-0 flex-1 pb-1.5">
                        <Wave
                          path={path}
                          from={(from / duration) * bars}
                          to={(to / duration) * bars}
                        />
                      </span>
                    )}
                  </motion.div>
                )
              })}
            </div>
          ))}
        </div>

        {canPlay && (
          <>
            {aim !== null && (
              <>
                <span
                  className="pointer-events-none absolute inset-y-0 w-px bg-foreground/60"
                  style={{ left: percent(aim) }}
                />
                <span
                  className="pointer-events-none absolute top-full z-10 mt-1 max-w-80 truncate rounded-md bg-foreground px-2.5 py-1 text-sm font-medium text-background"
                  // Never past the ends of the bar.
                  style={{ left: percent(aim), translate: `-${percent(aim)}` }}
                  aria-hidden="true"
                >
                  {formatTime(aim)} {heardAt(aim)}
                </span>
              </>
            )}
            <span
              ref={head}
              className="pointer-events-none absolute -inset-y-1.5 w-1 -translate-x-1/2 rounded-full bg-foreground ring-2 ring-card"
              aria-hidden="true"
            />
            <input
              type="range"
              min={0}
              max={duration}
              step={0.1}
              value={Math.min(time, duration)}
              aria-label="Place in your clip"
              aria-valuetext={`${formatTime(time)}, ${heardAt(time)}`}
              className="timeline-range absolute inset-0 h-full w-full cursor-pointer rounded-md"
              onChange={(event) => player.seek(Number(event.target.value))}
              onPointerUp={() => void player.play()}
              onPointerMove={(event) => {
                if (event.pointerType === "touch") return
                const box = event.currentTarget.getBoundingClientRect()
                const share = (event.clientX - box.left) / box.width
                setAim(Math.min(1, Math.max(0, share)) * duration)
              }}
              onPointerLeave={() => setAim(null)}
              onKeyDown={(event) => {
                const { key } = event
                const way =
                  key === "ArrowRight" || key === "ArrowUp"
                    ? 1
                    : key === "ArrowLeft" || key === "ArrowDown"
                      ? -1
                      : 0
                if (way) {
                  player.seek(Math.min(duration, Math.max(0, now() + way * NUDGE)))
                } else if (key === " " || key === "Enter") {
                  if (playing) player.pause()
                  else void player.play()
                } else return
                event.preventDefault()
              }}
            />
          </>
        )}
      </div>

      <div
        className="relative mt-2 h-5 text-sm text-muted-foreground tabular-nums"
        aria-hidden="true"
      >
        {ticks.map((tick) => (
          <span
            key={tick}
            className={tick ? "absolute -translate-x-1/2" : "absolute"}
            style={{ left: percent(tick) }}
          >
            {formatTime(tick)}
          </span>
        ))}
      </div>
      {!canPlay && (
        <p className="mt-2 text-sm text-muted-foreground">
          {player.failed
            ? "Your browser can't play this kind of file, but the times still hold."
            : "This browser no longer has the clip, so it can't be played here. The times still hold."}
        </p>
      )}
    </div>
  )
}
