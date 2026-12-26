import { useEffect, useMemo, useRef, useState, type RefObject } from "react"
import { useInView } from "framer-motion"

import { MATCH, MAYBE, SHIFTS, songSeconds, SPEEDS } from "@/lib/bench"
import { changesText } from "@/lib/bend-text"
import { COBALT, figureFor, GROUNDS, type Ground } from "@/lib/chladni"
import { count, formatDuration } from "@/lib/format"
import type { Drawing, Inks } from "@/lib/page-sand"
import { ACCENT, figureImage, SHAPE } from "@/lib/sand-shapes"
import { SoundLines } from "@/components/lab/sound-lines"
import type { Take } from "@/components/landing/bench"
import { useStation } from "@/components/landing/sand-page"
import { useTheme } from "@/components/theme/theme-provider"
import { cn } from "@/lib/utils"

const STEPS = [
  {
    title: "Cut it into windows",
    body: "The sound becomes two-second windows, a new one every second. Each is boiled down to 128 numbers that change little when the sound is bent.",
  },
  {
    title: "Pull a shortlist",
    body: "The five songs whose windows line up best in time are pulled from the catalogue, plus up to three that share the clip's loudest peaks.",
  },
  {
    title: "Slide it along each song",
    body: "The clip's real audio is moved along every shortlisted song, at speeds from 0.80 to 1.25 and up to six semitones either way. This grid is the search for the clip you bent above.",
  },
  {
    title: "Give a verdict",
    body: "The best fit decides the song, the moment it starts and the confidence. High, medium or low: a low one is never presented as a match.",
  },
]

const ground = (name: string) => GROUNDS.find((ground) => ground.name === name)!
const inks = (ground: Ground, accent: string): Inks => ({
  ground,
  shape: ground.sand,
  accent,
  loose: ground.sand,
})

/** The first three steps share a colour. The verdict brings the song's own. */
const calm = (dark: boolean) =>
  dark ? inks(ground("forest"), "#ffc629") : inks(ground("mint"), "#1f3dff")

/** What the sand does while a step is being read. */
interface Shape {
  draw: Drawing
  inks: Inks
  /** 0: clear. 1: it doesn't hold together. */
  blur: number
  caption: string
}

const BARS = 64

/** The loudness of a recording as bars, in shares of the tallest. */
function barsOf(samples: Float32Array): number[] {
  const each = Math.floor(samples.length / BARS)
  const loud = Array.from({ length: BARS }, (_, i) => {
    let sum = 0
    for (let k = i * each; k < (i + 1) * each; k++) sum += samples[k] ** 2
    return Math.sqrt(sum)
  })
  const most = Math.max(...loud, 1e-9)
  return loud.map((value) => 0.06 + 0.94 * (value / most) ** 1.4)
}

/** The sound on top, and the windows it is cut into below. */
function windows(take: Take | null, dark: boolean): Shape {
  const song = take?.song
  const seconds = Math.floor(song ? songSeconds(song) : 10)
  const cut = seconds - 1
  return {
    draw: (context, width, height) => {
      const bars = song ? barsOf(song.samples) : Array.from({ length: BARS }, () => 0.06)
      const tall = height * 0.44
      const step = width / BARS
      const bar = (x: number, y: number, wide: number, high: number) => {
        context.beginPath()
        context.roundRect(x, y, wide, high, Math.min(wide, high) / 2)
        context.fill()
      }
      context.fillStyle = SHAPE
      bars.forEach((share, i) =>
        bar((i + 0.2) * step, (tall * (1 - share)) / 2, step * 0.6, tall * share)
      )
      context.fillStyle = ACCENT
      const each = (height * 0.48) / cut
      for (let i = 0; i < cut; i++) {
        const top = height * 0.52 + i * each
        bar((i * width) / seconds, top, (2 * width) / seconds, Math.min(each * 0.66, 22))
      }
    },
    inks: calm(dark),
    blur: 0,
    caption: `${seconds} seconds of ${song?.name ?? "sound"}, ${count(cut, "overlapping window")}`,
  }
}

const SLEEVES = 30
const BY_TIME = [3, 8, 16, 21, 25]
const BY_PEAKS = [6, 12, 28]

/** A catalogue of figures, with the few that are picked standing out. */
function shortlist(take: Take | null, dark: boolean): Shape {
  const id = take?.song.id
  return {
    draw: (context, width, height) => {
      const columns = width > height ? 6 : 5
      const rows = SLEEVES / columns
      const cell = Math.min(width / columns, height / rows)
      const left = (width - cell * columns) / 2
      const top = (height - cell * rows) / 2
      const line = Math.max(3, cell * 0.035)
      for (let i = 0; i < SLEEVES; i++) {
        const x = left + (i % columns) * cell
        const y = top + Math.floor(i / columns) * cell
        const byTime = BY_TIME.includes(i)
        const picked = byTime || BY_PEAKS.includes(i)
        const own = i === BY_TIME[0] && id
        const size = cell * (picked ? 0.7 : 0.56)
        const gap = (cell - size) / 2
        context.globalAlpha = picked ? 1 : 0.32
        context.drawImage(
          figureImage(figureFor(own || `sleeve-${i}`), own ? ACCENT : SHAPE, 90),
          x + gap,
          y + gap,
          size,
          size
        )
        if (!picked) continue
        const around = cell * 0.42
        context.strokeStyle = own ? ACCENT : SHAPE
        context.lineWidth = line
        context.setLineDash(byTime ? [] : [around * 0.3, around * 0.22])
        context.beginPath()
        context.arc(x + cell / 2, y + cell / 2, around, 0, Math.PI * 2)
        context.stroke()
      }
    },
    inks: calm(dark),
    blur: 0,
    caption: "A full ring lines up in time, a broken one shares peaks",
  }
}

/** How well the clip fits its song at every speed and pitch. */
function search(take: Take | null, dark: boolean): Shape {
  const found = take?.result.found
  return {
    draw: (context, width, height) => {
      const best = found ? Math.max(...found.grid) : 1
      const each = Math.min(width / SPEEDS.length, height / SHIFTS.length)
      const left = (width - each * SPEEDS.length) / 2
      const top = (height - each * SHIFTS.length) / 2
      SHIFTS.forEach((_, row) =>
        SPEEDS.forEach((_, column) => {
          const fit = found ? found.grid[row * SPEEDS.length + column] / best : 0
          context.fillStyle = fit === 1 ? ACCENT : SHAPE
          context.beginPath()
          context.arc(
            left + (column + 0.5) * each,
            top + (SHIFTS.length - row - 0.5) * each,
            each * (0.07 + 0.42 * Math.max(0, fit) ** 3),
            0,
            Math.PI * 2
          )
          context.fill()
        })
      )
    },
    inks: calm(dark),
    blur: 0,
    caption: found
      ? `Slower to faster, lower to higher. ${take!.best.name} fits best, at ${found.fit.toFixed(2)}`
      : "Slower to faster, lower to higher",
  }
}

/** The figure of the song that was found, as clear as the match is. */
function verdict(take: Take | null): Shape {
  const found = take?.result.found
  const named = take && found && found.fit >= MAYBE ? take.best : null
  const changes = named ? changesText(found!.speed, found!.shift) : ""
  const sure = named && found!.fit >= MATCH
  const at = named && formatDuration(named.start + found!.from)
  const plate = named?.ground ?? COBALT
  return {
    draw: (context, width, height) => {
      const size = Math.min(width, height)
      const image = figureImage(figureFor(named?.id ?? "verdict"), SHAPE, 360)
      context.drawImage(image, (width - size) / 2, (height - size) / 2, size, size)
    },
    inks: inks(plate, plate.sand),
    blur: sure ? 0 : named ? 0.12 : 0.8,
    caption: named
      ? `${sure ? "It's" : "Maybe"} ${named.name}, ${at} in${changes && `, ${changes}`}`
      : found
        ? "No clear match"
        : "Listening",
  }
}

const SHAPES = [windows, shortlist, search, verdict]

function Step({
  index,
  active,
  onActive,
  shape,
  shared,
}: {
  index: number
  active: boolean
  onActive: (index: number) => void
  shape: Shape
  /** Where the sand goes; null for a place under the words. */
  shared: RefObject<HTMLDivElement | null> | null
}) {
  const item = useRef<HTMLLIElement>(null)
  const own = useRef<HTMLDivElement>(null)
  // The same line at which the sand turns to the next shape.
  const reached = useInView(item, { margin: "-61% 0px -38% 0px" })
  useEffect(() => {
    if (reached) onActive(index)
  }, [reached, index, onActive])

  useStation({
    place: shared ?? own,
    when: item,
    draw: shape.draw,
    inks: shape.inks,
    figure: FIGURES[index],
    density: 0.35,
    agitation: 0,
    blur: shape.blur,
  })

  return (
    <li
      ref={item}
      className={cn(
        "py-8 transition-opacity duration-300 lg:flex lg:min-h-[78svh] lg:flex-col lg:justify-center",
        !active && "lg:opacity-70"
      )}
    >
      <div data-clear className="w-fit">
        <h3 className="display text-3xl sm:text-4xl">
          {index + 1}. {STEPS[index].title}
        </h3>
        <p className="mt-4 max-w-md text-lg">{STEPS[index].body}</p>
      </div>
      {!shared && (
        <>
          <div ref={own} className="mt-8 h-80 sm:h-104" />
          <p data-clear className="mt-4 w-fit font-medium">
            {shape.caption}
          </p>
        </>
      )}
    </li>
  )
}

const FIGURES = STEPS.map(({ title }) => figureFor(title))

/** How a check works, told with the clip that was bent above. */
export function Method({ take }: { take: Take | null }) {
  const { theme } = useTheme()
  const place = useRef<HTMLDivElement>(null)
  const [active, setActive] = useState(0)
  const [wide, setWide] = useState(() => matchMedia("(min-width: 64rem)").matches)
  useEffect(() => {
    const query = matchMedia("(min-width: 64rem)")
    const update = () => setWide(query.matches)
    query.addEventListener("change", update)
    return () => query.removeEventListener("change", update)
  }, [])
  const shapes = useMemo(() => SHAPES.map((shape) => shape(take, theme === "dark")), [take, theme])

  return (
    <section id="how" className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:py-28">
      <h2 data-clear className="display w-fit max-w-4xl text-5xl sm:text-7xl">
        <SoundLines strikes>From a clip to a name</SoundLines>
      </h2>
      <div className="mt-8 lg:mt-0 lg:grid lg:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)] lg:gap-20">
        <ol>
          {STEPS.map(({ title }, index) => (
            <Step
              key={title}
              index={index}
              active={active === index}
              onActive={setActive}
              shape={shapes[index]}
              shared={wide ? place : null}
            />
          ))}
        </ol>
        {wide && (
          <div>
            <div className="sticky top-[14svh] flex h-[72svh] flex-col gap-6">
              <div ref={place} className="min-h-0 flex-1" />
              <p
                key={shapes[active].caption}
                data-clear
                className="swap-in w-fit self-center text-lg font-medium"
              >
                {shapes[active].caption}
              </p>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}
