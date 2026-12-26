import { useRef } from "react"

import { figureFor, GROUNDS } from "@/lib/chladni"
import type { Drawing } from "@/lib/page-sand"
import { SHAPE, within } from "@/lib/sand-shapes"
import { SoundLines } from "@/components/lab/sound-lines"
import { useStation } from "@/components/landing/sand-page"
import { useTheme } from "@/components/theme/theme-provider"

const LEVELS = [
  { name: "Easy", named: 99, pieces: 102 },
  { name: "Medium", named: 98, pieces: 102 },
  { name: "Hard", named: 87, pieces: 100 },
]

const PINK = GROUNDS.find(({ name }) => name === "pink")!
const PLUM = GROUNDS.find(({ name }) => name === "plum")!
const inksOf = (ground: typeof PINK) => ({
  ground,
  shape: ground.sand,
  accent: ground.sand,
  loose: ground.sand,
})
const INKS = { light: inksOf(PINK), dark: inksOf(PLUM) }
const FIGURE = figureFor("results")

/** A heap of sand for each piece that was named, and an open ring for each miss. */
const draw: Drawing = (context) => {
  const holder = document.querySelector<HTMLElement>("[data-dots]")
  if (!holder) return
  context.fillStyle = context.strokeStyle = SHAPE
  for (const dot of holder.querySelectorAll<HTMLElement>("[data-dot]")) {
    const { x, y, width } = within(dot, holder)
    const line = Math.max(2, width * 0.12)
    // A ring needs its share of the sand to be seen as one.
    context.globalAlpha = dot.dataset.dot === "missed" ? 1 : 0.6
    const missed = dot.dataset.dot === "missed"
    context.beginPath()
    context.arc(x + width / 2, y + width / 2, width / 2 - (missed ? line : 0), 0, Math.PI * 2)
    context.lineWidth = line
    if (missed) context.stroke()
    else context.fill()
  }
}

function Level({ name, named, pieces }: (typeof LEVELS)[number]) {
  return (
    <div>
      <h3 data-clear className="w-fit text-2xl font-semibold">
        {name}
      </h3>
      <p data-clear className="display mt-1 w-fit text-6xl">
        {named} <span className="display-narrow text-3xl">of {pieces}</span>
      </p>
      <div className="mt-6 grid grid-cols-12 gap-1.5" aria-hidden="true">
        {Array.from({ length: pieces }, (_, i) => (
          <span key={i} data-dot={i < named ? "named" : "missed"} className="aspect-square" />
        ))}
      </div>
    </div>
  )
}

export function Results() {
  const section = useRef<HTMLElement>(null)
  const place = useRef<HTMLDivElement>(null)
  const { theme } = useTheme()
  useStation({
    place,
    when: section,
    draw,
    inks: INKS[theme],
    figure: FIGURE,
    density: 0.3,
    agitation: 0,
    blur: 0,
  })

  return (
    <section ref={section} id="results">
      <div className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:py-28">
        <h2 data-clear className="display max-w-5xl text-5xl sm:text-7xl">
          <SoundLines strikes>It named the right song 284 times out of 304</SoundLines>
        </h2>
        <p data-clear className="mt-6 max-w-2xl text-lg">
          Pex publishes songs that have been altered at three levels, for testing systems like this
          one. WaveID was scored once on the small sets of version 2, on 25 December 2026, with
          nothing tuned on them. Each dot is one altered piece, and an open one is a miss.
        </p>
        <div
          ref={place}
          data-dots
          className="relative mt-14 grid gap-14 md:grid-cols-3 md:gap-10 lg:gap-16"
        >
          {LEVELS.map((level) => (
            <Level key={level.name} {...level} />
          ))}
        </div>
        <p data-clear className="mt-14 max-w-2xl text-xl font-semibold">
          264 pieces got a &ldquo;high&rdquo; confidence. All 264 were right. Most of the misses on
          the hard set had noise added.
        </p>
      </div>
    </section>
  )
}
