import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { Link } from "react-router-dom"
import { useQueryClient } from "@tanstack/react-query"
import {
  animate,
  motion,
  useMotionValue,
  useMotionValueEvent,
  useReducedMotion,
  useTransform,
  type MotionValue,
} from "framer-motion"
import { ArrowUpRight, ChevronLeft, ChevronRight, Pause, Play } from "lucide-react"

import { getTrack, type CatalogueTrack } from "@/lib/api"
import { audioLevel } from "@/lib/audio"
import { figureFor, groundFor } from "@/lib/chladni"
import { formatDuration, trackName } from "@/lib/format"
import { FROM_CRATE, isPlainClick, isTravelling, useTravel } from "@/lib/open-song"
import { playPreview, togglePreview, usePreview } from "@/lib/preview"
import { cn } from "@/lib/utils"
import { Plate } from "@/components/lab/plate"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { Vinyl } from "@/components/lab/vinyl"
import { Button } from "@/components/ui/button"

/** Records drawn behind the one in front, and on the pile in front of it. */
const BEHIND = 8
const FLIPPED = 3
/** Pixels to drag for one record. */
const DRAG = 110
/** Further than this and the records in between are skipped. */
const FAR = 7
/** Long enough to flip past a record without waking its sand. */
const REST_MS = 220
const SPRING = { type: "spring", stiffness: 190, damping: 26 } as const

/** The record last in front, so that the crate is as you left it. */
let left: string | null = null

const clamp = (value: number, most: number) => Math.max(0, Math.min(most, value))

/** One record, `index - at` places behind the front. Below zero it has been flipped: it tips
 * over towards you and lands on the pile. */
function Record({
  track,
  index,
  total,
  at,
  size,
  front,
  awake,
  playing,
  onOpen,
  onPick,
}: {
  track: CatalogueTrack
  index: number
  total: number
  at: MotionValue<number>
  size: number
  front: boolean
  /** It has been in front for a moment. */
  awake: boolean
  playing: boolean
  onOpen: (event: React.MouseEvent) => void
  onPick: () => void
}) {
  const ground = groundFor(track.track_id)
  const name = trackName(track)
  const transform = useTransform(at, (now) => {
    const behind = index - now
    if (behind >= 0) {
      return `translate3d(0, ${-0.052 * size * behind}px, ${-0.15 * size * behind}px)`
    }
    const tipped = Math.min(1, -behind)
    const pile = Math.max(0, -behind - 1)
    return `translate3d(0, ${(0.03 * tipped + 0.035 * pile) * size}px, 0) rotateX(${-80 * tipped - 3 * pile}deg)`
  })
  const opacity = useTransform(at, (now) => {
    const behind = index - now
    return behind >= 0 ? clamp(BEHIND - behind, 1) : clamp(FLIPPED + behind, 1)
  })

  return (
    <motion.li
      className="absolute inset-0 origin-bottom [transform-style:preserve-3d]"
      style={{ transform, opacity, zIndex: total - index }}
      aria-hidden={!front}
    >
      <motion.div
        className="absolute top-[4%] right-0 h-[92%] w-[92%] backface-hidden"
        initial={false}
        animate={{ x: front && awake ? "34%" : "0%" }}
        transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
        data-travels={front ? "vinyl" : undefined}
        aria-hidden="true"
      >
        <Vinyl color={ground.plate} spinning={playing} />
      </motion.div>
      <div
        className="absolute inset-0 rounded-[3px] shadow-lg shadow-ink/25 [transform:rotateX(180deg)] backface-hidden"
        style={{ background: `color-mix(in srgb, ${ground.plate} 84%, ${ground.sand})` }}
        aria-hidden="true"
      />
      <Link
        to={`/catalogue/${track.track_id}`}
        state={FROM_CRATE}
        draggable={false}
        tabIndex={-1}
        aria-label={`Open ${name}`}
        onClick={(event) => {
          if (front) return onOpen(event)
          event.preventDefault()
          onPick()
        }}
        className="group absolute inset-0 block backface-hidden"
        data-travels={front ? "sleeve" : undefined}
        data-behind={front ? undefined : ""}
      >
        <span
          className="absolute inset-0 block overflow-hidden rounded-[3px] shadow-xl shadow-ink/25 transition-transform duration-200 group-data-[behind]:group-hover:-translate-y-3"
          style={{ backgroundColor: ground.plate, color: ground.sand }}
        >
          <Print
            id={track.track_id}
            resolution={front ? 240 : 96}
            className="absolute inset-0 h-full w-full [&>canvas]:inset-0 [&>canvas]:h-full [&>canvas]:w-full"
          />
          {front && awake && (
            <Plate
              figure={figureFor(track.track_id)}
              ground={ground}
              grains={6500}
              level={audioLevel}
              playing={playing}
              settled
              className="absolute inset-0"
            />
          )}
          {/* What shows of a record further back. */}
          <span
            className="absolute inset-x-0 top-0 flex h-[7.5%] items-center px-[4%] text-xs font-semibold"
            style={{ backgroundColor: ground.plate }}
          >
            <span className="truncate">{name}</span>
          </span>
        </span>
      </Link>
    </motion.li>
  )
}

/** Every record as a stripe in its own colour. Drag along it to go far quickly. */
function Strip({
  tracks,
  at,
  now,
  onFlip,
}: {
  tracks: CatalogueTrack[]
  at: MotionValue<number>
  now: number
  onFlip: (to: number) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const total = tracks.length
  const place = useTransform(at, (value) => `${((clamp(value, total - 1) + 0.5) / total) * 100}%`)

  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const scale = window.devicePixelRatio || 1
      element.width = Math.round(entry.contentRect.width * scale)
      element.height = Math.round(entry.contentRect.height * scale)
      const context = element.getContext("2d")
      if (!context) return
      const each = element.width / tracks.length
      const gap = each > 6 * scale ? 2 * scale : 0
      tracks.forEach((track, i) => {
        context.fillStyle = groundFor(track.track_id).plate
        context.fillRect(i * each, 0, Math.max(1, each - gap), element.height)
      })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [tracks])

  return (
    <div className="relative h-8">
      <canvas ref={canvas} className="h-full w-full rounded-md" aria-hidden="true" />
      <motion.span
        className="pointer-events-none absolute -inset-y-1.5 w-1.5 -translate-x-1/2 rounded-full bg-foreground ring-2 ring-background"
        style={{ left: place }}
        aria-hidden="true"
      />
      <input
        type="range"
        min={0}
        max={total - 1}
        value={now}
        aria-label="Flip through your crate"
        aria-valuetext={`${trackName(tracks[now])}, ${now + 1} of ${total}`}
        className="timeline-range absolute inset-0 h-full w-full cursor-pointer rounded-md"
        onChange={(event) => onFlip(Number(event.target.value))}
      />
    </div>
  )
}

/** A crate of records to flip through, seen from the front. The one in front opens into its
 * song's page. */
export function Crate({ tracks }: { tracks: CatalogueTrack[] }) {
  const reduced = useReducedMotion() ?? false
  const client = useQueryClient()
  const travel = useTravel()
  const preview = usePreview()
  const last = tracks.length - 1
  const [start] = useState(() => tracks.findIndex((track) => track.track_id === left))
  // The first time, a few records are flipped back to show how it works.
  const at = useMotionValue(start >= 0 ? start : reduced ? 0 : Math.min(3, last))
  const target = useRef(Math.max(0, start))
  const [now, setNow] = useState(() => clamp(Math.round(at.get()), last))
  const [rested, setRested] = useState<string | null>(start >= 0 ? left : null)
  const stage = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState(0)
  const drag = useRef<{ x: number; y: number; from: number; moved: boolean } | null>(null)
  const dragged = useRef(false)

  const [landed] = useState(() => (isTravelling() ? left : null))
  const front = tracks[Math.min(now, last)]
  const id = front.track_id
  const isPlaying = preview.playing && preview.trackId === id

  useMotionValueEvent(at, "change", (value) => setNow(clamp(Math.round(value), last)))

  const flipTo = (to: number) => {
    const next = clamp(Math.round(to), last)
    target.current = next
    if (reduced) return at.jump(next)
    const gap = next - at.get()
    if (Math.abs(gap) > FAR) at.jump(next - Math.sign(gap) * FAR)
    animate(at, next, SPRING)
  }
  const flip = (by: number) => flipTo(target.current + by)

  // Also when songs are added or removed.
  useEffect(() => {
    if (at.get() === target.current && at.get() <= last) return
    target.current = clamp(target.current, last)
    const run = animate(at, target.current, { ...SPRING, stiffness: 60, damping: 16 })
    return () => run.stop()
  }, [at, last])

  // The sand wakes, and the song's page gets ready, once a record stays in front.
  const following = useRef(false)
  useEffect(() => {
    following.current = preview.playing && tracks.some((t) => t.track_id === preview.trackId)
  }, [preview, tracks])
  useEffect(() => {
    left = id
    const timer = window.setTimeout(() => {
      setRested(id)
      void client.prefetchQuery({ queryKey: ["track", id], queryFn: () => getTrack(id) })
      // Flip on while one plays, and you hear the next.
      if (following.current) void playPreview(id)
    }, REST_MS)
    return () => window.clearTimeout(timer)
  }, [id, client])

  // Measured before it is drawn: coming back from a song, its record needs a place to land.
  useLayoutEffect(() => {
    const element = stage.current
    if (!element) return
    // Room for the vinyl to come out at the side.
    const measure = () => setSize(Math.round(Math.min(330, element.clientWidth / 1.66)))
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  // A sideways swipe on a trackpad flips; scrolling the page is left alone.
  const moves = useRef({ flip, flipTo, last })
  useEffect(() => {
    moves.current = { flip, flipTo, last }
  })
  // The arrow keys flip from anywhere on the page, but not in a field or with Alt, which goes
  // back a page.
  useEffect(() => {
    const press = (event: KeyboardEvent) => {
      const by = { ArrowRight: 1, ArrowLeft: -1 }[event.key]
      if (!by || event.defaultPrevented) return
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
      if ((event.target as Element).closest?.("input, textarea, select, [role=dialog]")) return
      event.preventDefault()
      moves.current.flip(by)
    }
    window.addEventListener("keydown", press)
    return () => window.removeEventListener("keydown", press)
  }, [])
  useEffect(() => {
    const element = stage.current
    if (!element) return
    let timer = 0
    const wheel = (event: WheelEvent) => {
      if (Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return
      event.preventDefault()
      at.stop()
      at.set(clamp(at.get() + event.deltaX / DRAG, moves.current.last))
      window.clearTimeout(timer)
      timer = window.setTimeout(() => moves.current.flipTo(at.get()), 90)
    }
    element.addEventListener("wheel", wheel, { passive: false })
    return () => {
      window.clearTimeout(timer)
      element.removeEventListener("wheel", wheel)
    }
  }, [at])

  const release = () => {
    if (drag.current?.moved)
      flipTo(at.get() + clamp(Math.abs(at.getVelocity()) * 0.16, 6) * Math.sign(at.getVelocity()))
    drag.current = null
  }

  const open = (event: React.MouseEvent) => {
    if (!isPlainClick(event)) return
    event.preventDefault()
    travel(`/catalogue/${id}`, FROM_CRATE)
  }

  const from = Math.max(0, now - FLIPPED)
  const shown = tracks.slice(from, now + BEHIND + 2)

  return (
    <section aria-label="Your records">
      <div className="grid grid-cols-1 items-center gap-x-10 gap-y-4 md:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <div
          ref={stage}
          className="cursor-grab touch-pan-y select-none active:cursor-grabbing"
          onPointerDown={(event) => {
            if (event.button) return
            dragged.current = false
            drag.current = { x: event.clientX, y: event.clientY, from: at.get(), moved: false }
          }}
          onPointerMove={(event) => {
            const start = drag.current
            if (!start) return
            // Pulling a record towards you works too, where that doesn't scroll the page.
            const down = event.pointerType === "mouse" ? event.clientY - start.y : 0
            const by = down - (event.clientX - start.x)
            if (!start.moved) {
              if (Math.abs(by) < 6) return
              start.moved = true
              dragged.current = true
              at.stop()
              event.currentTarget.setPointerCapture(event.pointerId)
            }
            at.set(clamp(start.from + by / DRAG, last))
          }}
          onPointerUp={release}
          onPointerCancel={release}
          onClickCapture={(event) => {
            if (!dragged.current) return
            event.preventDefault()
            event.stopPropagation()
            dragged.current = false
          }}
        >
          <ol
            className="relative mx-auto [perspective-origin:50%_-25%] md:ml-[11%]"
            style={{
              width: size,
              height: size,
              marginTop: size * 0.4,
              marginBottom: size * 0.3,
              perspective: size * 4,
            }}
          >
            {size > 0 &&
              shown.map((track, i) => (
                <Record
                  key={track.track_id}
                  track={track}
                  index={from + i}
                  total={tracks.length}
                  at={at}
                  size={size}
                  front={from + i === now}
                  awake={rested === track.track_id}
                  playing={isPlaying && track.track_id === id}
                  onOpen={open}
                  onPick={() => flipTo(from + i)}
                />
              ))}
          </ol>
        </div>

        <div className="min-w-0 space-y-6">
          {/* Room for the longest name, so that the buttons stay under the pointer. */}
          <div
            aria-live="polite"
            className="min-h-30 md:flex md:min-h-48 md:flex-col md:justify-end lg:min-h-60"
          >
            <div key={id} className={cn("space-y-2", id !== landed && "swap-in")}>
              <h2
                className="display w-fit max-w-full text-4xl leading-[1.1]! wrap-anywhere sm:text-5xl lg:text-6xl"
                data-travels="name"
              >
                <SoundLines playing={isPlaying}>
                  <span className="line-clamp-2 md:line-clamp-3">{trackName(front)}</span>
                </SoundLines>
              </h2>
              <p className="truncate text-lg text-muted-foreground">
                {[front.artist, formatDuration(front.duration)].filter(Boolean).join(", ")}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              onClick={() => void togglePreview(id)}
              aria-label={`${isPlaying ? "Pause" : "Play"} ${trackName(front)}`}
            >
              {isPlaying ? <Pause className="fill-current" /> : <Play className="fill-current" />}
              {isPlaying ? "Pause" : "Play"}
            </Button>
            <Button variant="outline" asChild>
              <Link to={`/catalogue/${id}`} state={FROM_CRATE} onClick={open}>
                Open song
                <ArrowUpRight />
              </Link>
            </Button>
          </div>
          {last > 0 && (
            <div className="space-y-5">
              <div className="flex items-center gap-1">
                <Button
                  variant="secondary"
                  size="icon"
                  aria-label="Previous record"
                  disabled={now === 0}
                  onClick={() => flip(-1)}
                >
                  <ChevronLeft />
                </Button>
                <Button
                  variant="secondary"
                  size="icon"
                  aria-label="Next record"
                  disabled={now === last}
                  onClick={() => flip(1)}
                >
                  <ChevronRight />
                </Button>
                <span className="ml-3 text-muted-foreground">
                  {now + 1} of {tracks.length}
                </span>
              </div>
              <Strip tracks={tracks} at={at} now={now} onFlip={flipTo} />
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
