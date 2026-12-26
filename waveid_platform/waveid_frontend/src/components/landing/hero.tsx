import { useEffect, useMemo, useRef, useState } from "react"
import { Link } from "react-router-dom"
import {
  animate,
  motion,
  motionValue,
  useMotionTemplate,
  useReducedMotion,
  useSpring,
} from "framer-motion"
import { Headphones, Square } from "lucide-react"

import { audioLevel } from "@/lib/audio"
import { benchSongs } from "@/lib/bench-songs"
import { changesText } from "@/lib/bend-text"
import { figureFor, HOUSE_FIGURE, type Ground } from "@/lib/chladni"
import { formatDuration } from "@/lib/format"
import { SPREAD } from "@/lib/listener"
import { useShow, type Show } from "@/lib/showcase"
import { cn } from "@/lib/utils"
import { Logo } from "@/components/brand/logo"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { usePageSand, useStation } from "@/components/landing/sand-page"
import { MutedNote } from "@/components/layout/muted-note"
import { ThemeToggle } from "@/components/theme/theme-toggle"
import { Button } from "@/components/ui/button"

const ANCHORS = [
  { href: "#bend", name: "Bend a song" },
  { href: "#how", name: "How it works" },
  { href: "#results", name: "Results" },
]

const NARROW = 62
const WIDE = 128
/** The width of a song that hasn't been changed. */
const PLAIN = 100
const PITCH = "Pitch it."

/** "Stretch it." is as wide as the clip playing was stretched, or else as the pointer is far
 * across the page. */
function StretchLine({
  reach,
  speed,
  sounding,
}: {
  reach: React.RefObject<HTMLElement | null>
  speed: number | null
  sounding: boolean
}) {
  const reduced = useReducedMotion()
  const width = useSpring(reduced ? WIDE : NARROW, { stiffness: 120, damping: 14 })
  const stretch = useMotionTemplate`${width}%`

  useEffect(() => {
    if (reduced) return
    if (speed !== null) {
      // A slower song is a longer one.
      width.set(Math.min(WIDE, Math.max(NARROW, PLAIN + (1 - speed) * 180)))
      return
    }
    const element = reach.current
    if (!element) return
    const opening = animate(width, WIDE, { delay: 0.35, type: "spring", stiffness: 60, damping: 9 })
    const follow = (event: PointerEvent) => {
      if (event.pointerType !== "mouse") return
      opening.stop()
      width.set(NARROW + (WIDE - NARROW) * Math.min(1, (event.clientX / innerWidth) * 1.25))
    }
    const release = () => width.set(WIDE)
    element.addEventListener("pointermove", follow)
    element.addEventListener("pointerleave", release)
    return () => {
      opening.stop()
      element.removeEventListener("pointermove", follow)
      element.removeEventListener("pointerleave", release)
    }
  }, [reach, reduced, width, speed])

  return (
    <motion.span
      data-clear
      className="block w-fit whitespace-nowrap"
      style={{ fontStretch: stretch }}
    >
      <SoundLines playing={sounding}>Stretch it.</SoundLines>
    </motion.span>
  )
}

/** The letters climb a scale once, then sit back down. During the show they stay as high or
 * low as the clip was shifted. */
function PitchLine({ shift, sounding }: { shift: number | null; sounding: boolean }) {
  const reduced = useReducedMotion()
  // Shared by every line the letters are cut into, so that they climb together.
  const [heights] = useState(() => [...PITCH].map(() => motionValue("0em")))
  useEffect(() => {
    if (reduced) return
    const runs = heights.map((height, index) =>
      shift === null
        ? animate(height, ["0em", `${-0.045 * index}em`, "0em"], {
            delay: 1 + index * 0.05,
            duration: 1.1,
            times: [0, 0.4, 1],
            ease: "easeInOut",
          })
        : animate(height, `${-0.008 * shift * index}em`, {
            type: "spring",
            stiffness: 260,
            damping: 16,
            delay: index * 0.02,
          })
    )
    return () => runs.forEach((run) => run.stop())
  }, [heights, reduced, shift])

  return (
    <span data-clear className="block w-fit whitespace-nowrap" style={{ fontStretch: "118%" }}>
      <SoundLines playing={sounding} beyond={0.4}>
        {[...PITCH].map((letter, index) => (
          <motion.span
            key={index}
            className="inline-block whitespace-pre"
            style={{ y: heights[index] }}
          >
            {letter}
          </motion.span>
        ))}
      </SoundLines>
    </span>
  )
}

function status({ phase, bend, now, named, total }: Show): string {
  if (phase === "loading") return "Getting the songs."
  if (phase === "done") {
    return named.length === total
      ? `It named all ${total}, from three seconds of each.`
      : `It named ${named.length} of ${total}, from three seconds of each.`
  }
  if (phase === "original" && now) {
    const by = now.song.artist ? ` by ${now.song.artist}` : ""
    return `Now the original${by}, from the same moment.`
  }
  if (now) return `Found it, at ${formatDuration(now.at)} in the song.`
  return bend ? `Playing something ${changesText(bend.speed, bend.shift)}.` : ""
}

export function Hero({ home }: { home: Ground }) {
  const section = useRef<HTMLElement>(null)
  const avatar = useRef<HTMLDivElement>(null)
  const sand = usePageSand()
  const { show, play, stop, beat } = useShow()
  const { phase, now, named } = show
  const sounding = phase === "clip" || phase === "original"
  const busy = sounding || phase === "loading"
  const ground = now?.song.ground ?? home
  // The original is back at its own speed and pitch, and so are the words.
  const bent = phase === "clip" ? show.bend : null
  const [figure, setFigure] = useState(HOUSE_FIGURE)

  // The sand keeps the last song's figure while it listens to the next.
  const heard = now?.song.id
  const wanted = heard ? figureFor(heard) : sounding ? null : HOUSE_FIGURE
  if (wanted && JSON.stringify(wanted) !== JSON.stringify(figure)) setFigure(wanted)

  const inks = useMemo(
    () => ({ ground, shape: ground.sand, accent: ground.sand, loose: ground.sand }),
    [ground]
  )
  useStation({
    place: avatar,
    when: section,
    draw: null,
    inks,
    figure,
    density: 1,
    agitation: sounding && !now ? 0.6 : 0,
    blur: 0,
  })

  useEffect(() => {
    const { avatar: listener } = sand
    listener.bpm = show.bpm
    listener.follow = sounding ? beat : null
    listener.mood = now ? "sure" : "listening"
    // Music is loud nearly all the time, so its beat decides when the sand jumps.
    sand.avatarLevel = sounding
      ? () => audioLevel() * (0.3 + 0.9 * listener.pulse())
      : listener.pulse
    sand.wake()
  }, [sand, show.bpm, sounding, beat, now])

  useEffect(() => sand.avatar.showOnCups(figure), [sand, figure])

  const found = now ? `${named.length} ${now.song.id}` : null
  useEffect(() => {
    if (found) sand.react()
  }, [sand, found])

  // No sound from something that has been scrolled away.
  useEffect(() => {
    if (!section.current || !busy) return
    const seen = new IntersectionObserver(([entry]) => !entry.isIntersecting && stop(), {
      rootMargin: "-25% 0px 0px 0px",
    })
    seen.observe(section.current)
    return () => seen.disconnect()
  }, [busy, stop])

  return (
    <section ref={section} className="relative flex min-h-svh flex-col overflow-x-clip">
      <header className="mx-auto flex w-full max-w-[100rem] items-center gap-2 px-5 py-4 sm:px-8">
        <Link to="/" data-clear className="mr-auto rounded-md" aria-label="WaveID home">
          <Logo className="[&_path]:stroke-primary-foreground [&_rect]:fill-primary" />
        </Link>
        <div data-clear className="flex items-center gap-2">
          <nav aria-label="On this page" className="hidden items-center gap-1 lg:flex">
            {ANCHORS.map(({ href, name }) => (
              <a
                key={href}
                href={href}
                className="rounded-full px-4 py-2 text-sm font-semibold hover:bg-secondary"
              >
                {name}
              </a>
            ))}
            <a
              href="/docs"
              target="_blank"
              rel="noreferrer"
              className="rounded-full px-4 py-2 text-sm font-semibold hover:bg-secondary"
            >
              API docs
            </a>
          </nav>
          <MutedNote className="hover:bg-secondary" />
          <ThemeToggle className="hover:bg-secondary" />
          <Button asChild>
            <Link to="/dashboard">Open app</Link>
          </Button>
        </div>
      </header>

      <div className="mx-auto grid w-full max-w-[100rem] flex-1 items-center gap-x-10 px-5 pt-4 sm:px-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,28rem)] xl:grid-cols-[minmax(0,1fr)_minmax(0,32rem)]">
        <div className="@container relative z-10 lg:pb-14">
          <h1 className="display text-[clamp(2.5rem,min(13.4cqw,16svh),9rem)] leading-[0.94]">
            <StretchLine
              reach={section}
              speed={busy ? (bent?.speed ?? (sounding ? 1 : null)) : null}
              sounding={sounding}
            />
            <PitchLine shift={sounding ? (bent?.shift ?? 0) : null} sounding={sounding} />
            <span
              key={now?.song.id ?? "any"}
              data-clear
              className={cn("block w-fit whitespace-nowrap", now && "swap-in")}
              style={{ fontStretch: "68%" }}
            >
              <SoundLines playing={sounding}>
                {now ? `Still ${now.song.name}.` : "Still the same song."}
              </SoundLines>
            </span>
          </h1>

          {/* Both share one cell, so the buttons stay put when the show starts. */}
          <div className="mt-5 grid max-w-[38rem] items-start *:col-start-1 *:row-start-1 md:mt-7">
            <p
              data-clear
              className={cn(
                "text-lg font-medium transition-opacity duration-200 sm:text-xl",
                phase !== "idle" && "opacity-0"
              )}
              aria-hidden={phase !== "idle"}
            >
              WaveID names the songs in a clip or a whole set, even after they have been sped up,
              re-pitched, cut short or buried in noise. It checks your own catalogue and lets you
              hear each match beside the original.
            </p>
            {phase !== "idle" && (
              <div>
                <p key={status(show)} className="swap-in text-lg font-medium sm:text-xl">
                  {status(show)}
                </p>
                <ul className="mt-3 flex flex-wrap gap-x-4 gap-y-2">
                  {named.map(({ song }, index) => (
                    <li key={index} className="swap-in flex items-center gap-2 font-semibold">
                      <Print
                        id={song.id}
                        ground={song.ground}
                        className="w-9 ring-2 ring-primary"
                      />
                      {song.name}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
          <p className="sr-only" aria-live="polite">
            {now && phase === "clip" ? `Found ${now.song.name}` : phase === "done" && status(show)}
          </p>

          <div data-clear className="mt-6 flex w-fit flex-wrap gap-3 md:mt-7">
            <Button size="lg" asChild>
              <Link to="/query">Identify a clip</Link>
            </Button>
            <Button
              size="lg"
              variant="secondary"
              // As wide as its longest label, so that nothing moves when it changes.
              className="min-w-54"
              aria-pressed={busy}
              // So that it can start as soon as it is pressed.
              onPointerEnter={() => void benchSongs()}
              onFocus={() => void benchSongs()}
              onClick={() => (busy ? stop() : void play())}
            >
              {busy ? <Square /> : <Headphones />}
              {busy ? "Stop" : phase === "done" ? "Play them again" : "Play it some songs"}
            </Button>
          </div>
        </div>

        <div className="@container-size relative mx-auto h-88 w-full max-w-md self-end md:h-104 md:max-w-xl lg:h-[min(42rem,80svh)] lg:max-w-none">
          <div
            ref={avatar}
            className="pointer-events-none absolute inset-y-0 left-1/2 -translate-x-1/2 [--plate:calc(100cqw+2rem)] lg:[--plate:calc(100cqw+4rem)]"
            // Wide enough for the sound to fade out by itself. The page clips what is off screen.
            style={{ width: `max(var(--plate), ${SPREAD} * min(var(--plate), 100cqh))` }}
          />
        </div>
      </div>
    </section>
  )
}
