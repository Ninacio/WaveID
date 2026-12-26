import { useEffect, useRef, useState } from "react"
import { useInView, useReducedMotion } from "framer-motion"

import { audioContext, audioSpectrum } from "@/lib/audio"
import { LineSound } from "@/lib/line-sound"
import { cn } from "@/lib/utils"

/** Lines to each line of text, and the most in one headline. */
const LINES = 10
const MOST = 40

interface Cut {
  top: number
  height: number
}

/** Whole pixels, so that no seam shows between two lines at rest. */
function cut(element: HTMLElement, em: number, beyond: number): Cut[] {
  const over = Math.round(beyond * em)
  const height = element.offsetHeight + 2 * over
  const each = Math.max(3, Math.round(em / LINES), Math.ceil(height / MOST))
  return Array.from({ length: Math.ceil(height / each) }, (_, line) => ({
    top: line * each - over,
    height: Math.min(each, height - line * each),
  }))
}

const sizeOf = (element: HTMLElement) =>
  parseFloat(getComputedStyle(element.firstElementChild ?? element).fontSize)

const same = (a: Cut[], b: Cut[]) =>
  a.length === b.length && a[0]?.top === b[0]?.top && a.at(-1)?.height === b.at(-1)?.height

/** Big letters that are cut into lines while their sound plays: bass moves the lowest line,
 * treble the highest. In silence they are whole, and plain text throughout to anything that
 * reads the page. Put it inside the heading and any link: its content is drawn once per line. */
export function SoundLines({
  playing = false,
  strikes = false,
  beyond = 0.12,
  className,
  children,
}: {
  /** Whether what they name is being played. */
  playing?: boolean
  /** They swing once when they come into view. */
  strikes?: boolean
  /** How far the letters reach outside their box, above and below, in ems. */
  beyond?: number
  className?: string
  children: React.ReactNode
}) {
  const reduced = useReducedMotion() ?? false
  const box = useRef<HTMLSpanElement>(null)
  const lines = useRef<HTMLSpanElement>(null)
  const seen = useInView(box, { once: true, margin: "0px 0px -18% 0px" })
  const [cuts, setCuts] = useState<Cut[] | null>(null)
  const loop = useRef({ frame: 0, playing: false, strike: false, struck: false })

  useEffect(() => {
    const state = loop.current
    state.playing = playing && !reduced
    if (strikes && seen && !state.struck && !reduced) {
      state.struck = true
      state.strike = true
    }
    if (state.frame || !(state.playing || state.strike)) return

    let shape: Cut[] = []
    let sound = new LineSound(0)
    let em = 0
    let last = performance.now()
    const tick = (now: number) => {
      const element = box.current
      if (!element) return
      // The text or its width can change on the way.
      em = sizeOf(element)
      const wanted = cut(element, em, beyond)
      if (!same(wanted, shape)) {
        shape = wanted
        sound = new LineSound(shape.length)
        setCuts(shape)
      }
      if (state.strike) {
        state.strike = false
        sound.strike()
      }
      const seconds = Math.min(0.05, Math.max(0, now - last) / 1000)
      last = now
      const moving = state.playing
        ? sound.step(seconds, audioSpectrum(), audioContext().sampleRate / 2)
        : sound.step(seconds, null, 1)
      const drawn = lines.current?.children ?? []
      for (let line = 0; line < drawn.length; line++) {
        const offset = sound.offset(line)
        const tall = 1 - sound.gap(line)
        const { style } = drawn[line] as HTMLElement
        style.transform = `translateX(${(offset * em).toFixed(2)}px) scaleY(${tall.toFixed(3)})`
      }
      if (moving || state.playing) {
        state.frame = requestAnimationFrame(tick)
      } else {
        state.frame = 0
        setCuts(null)
      }
    }
    state.frame = requestAnimationFrame(tick)
  }, [playing, strikes, seen, reduced, beyond])

  useEffect(() => {
    const state = loop.current
    return () => {
      cancelAnimationFrame(state.frame)
      state.frame = 0
      state.struck = false
    }
  }, [])

  return (
    <span ref={box} className={cn("relative block", className)}>
      <span className={cn("block", cuts && "opacity-0")}>{children}</span>
      {cuts && (
        <span
          ref={lines}
          className="pointer-events-none absolute inset-0 select-none"
          aria-hidden="true"
        >
          {cuts.map(({ top, height }) => (
            <span
              key={top}
              className="absolute inset-x-0 block will-change-transform [overflow-y:clip]"
              style={{ top, height }}
            >
              <span className="absolute inset-x-0 block" style={{ top: -top }}>
                {children}
              </span>
            </span>
          ))}
        </span>
      )}
    </span>
  )
}
