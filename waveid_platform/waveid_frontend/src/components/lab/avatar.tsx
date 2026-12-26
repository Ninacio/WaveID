import { useEffect, useRef } from "react"

import { HOUSE_FIGURE, type Figure } from "@/lib/chladni"
import { Listener, plateSide, type Mood } from "@/lib/listener"
import { useStillSand } from "@/lib/preferences"

/** Grains for each pixel of its height, so that it looks as solid at any size. */
const DENSITY = 58

/** The avatar by itself, for a page with nothing else to show. It looks at the pointer. */
export function Avatar({
  mood = "listening",
  figure = HOUSE_FIGURE,
  color,
  className,
}: {
  mood?: Mood
  /** What its headphones show. */
  figure?: Figure
  /** Six hex digits. */
  color: string
  className?: string
}) {
  const still = useStillSand()
  const canvas = useRef<HTMLCanvasElement>(null)
  // Keyed by content: callers often build the figure while rendering.
  const shape = JSON.stringify(figure)

  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const side = plateSide(element.clientWidth, element.clientHeight)
    const avatar = new Listener(element, Math.round(Math.max(9000, side * DENSITY)), still)
    avatar.color = color
    avatar.mood = mood
    avatar.resting = mood === "nothing"
    avatar.showOnCups(JSON.parse(shape) as Figure)
    const resize = new ResizeObserver(([{ contentRect }]) =>
      avatar.resize(contentRect.width, contentRect.height)
    )
    resize.observe(element)
    const seen = new IntersectionObserver(([entry]) => avatar.setVisible(entry.isIntersecting))
    seen.observe(element)
    const look = (event: PointerEvent) => {
      const box = element.getBoundingClientRect()
      const size = plateSide(box.width, box.height)
      avatar.look(
        (event.clientX - box.left - box.width / 2) / size,
        (event.clientY - box.top - box.height * 0.45) / size
      )
    }
    if (!still) window.addEventListener("pointermove", look, { passive: true })
    return () => {
      window.removeEventListener("pointermove", look)
      resize.disconnect()
      seen.disconnect()
      avatar.stop()
    }
  }, [still, mood, shape, color])

  return <canvas ref={canvas} className={className} aria-hidden="true" />
}
