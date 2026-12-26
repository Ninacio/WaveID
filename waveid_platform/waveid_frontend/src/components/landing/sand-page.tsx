import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
  type RefObject,
} from "react"
import { useReducedMotion } from "framer-motion"

import { audioLevel } from "@/lib/audio"
import type { Ground } from "@/lib/chladni"
import { onPlate } from "@/lib/on-plate"
import { PageSand, type Station } from "@/lib/page-sand"

/** How long the avatar keeps looking at a pointer that has stopped. */
const LOOK_MS = 2500

/** What changes colour with the page. */
const TURNING = "[data-clear], [data-clear] :is(a, button, label)"

const SandContext = createContext<PageSand | null>(null)

/** The sand behind the page. */
// eslint-disable-next-line react-refresh/only-export-components
export function usePageSand() {
  const sand = useContext(SandContext)
  if (!sand) throw new Error("No sand behind this page")
  return sand
}

type Settings = Omit<Station, "place" | "when"> & {
  place: RefObject<HTMLElement | null>
  /** The place itself, unless given. */
  when?: RefObject<HTMLElement | null>
}

/** Has the page's sand take a shape in `place` while `when` is being read. */
// eslint-disable-next-line react-refresh/only-export-components
export function useStation({ place, when = place, ...settings }: Settings) {
  const sand = usePageSand()
  const { draw, inks, figure, density, agitation, blur } = settings
  const latest = useRef(settings)
  const station = useRef<ReturnType<PageSand["add"]> | null>(null)

  useEffect(() => {
    latest.current = { draw, inks, figure, density, agitation, blur }
    station.current?.update(latest.current)
  }, [draw, inks, figure, density, agitation, blur])

  useEffect(() => {
    if (!place.current || !when.current) return
    const added = sand.add({ ...latest.current, place: place.current, when: when.current })
    station.current = added
    return () => {
      station.current = null
      added.remove()
    }
  }, [sand, place, when])
}

/** One layer of sand, and one colour, behind everything on a page. Whatever is marked
 * `data-clear` is kept free of loose sand. */
export function SandPage({ ground, children }: { ground: Ground; children: ReactNode }) {
  const reduced = useReducedMotion() ?? false
  return (
    <Layer key={String(reduced)} still={reduced} first={ground}>
      {children}
    </Layer>
  )
}

function Layer({ still, first, children }: { still: boolean; first: Ground; children: ReactNode }) {
  const [sand] = useState(() => new PageSand(still))
  const canvas = useRef<HTMLCanvasElement>(null)
  const floor = useRef<HTMLDivElement>(null)
  const page = useRef<HTMLDivElement>(null)
  const [ground, setGround] = useState(first)
  // From then on the sand looks after it.
  const [start] = useState(first.plate)

  useEffect(() => {
    const element = canvas.current
    if (!element || !floor.current) return
    let timer = 0
    let turning: HTMLElement[] = []
    const settle = () => {
      for (const word of turning) word.style.transition = ""
      turning = []
    }
    sand.level = audioLevel
    // Words and buttons change as the colour reaches them, so that they can always be read.
    sand.onGround = (now, reach) => {
      window.clearTimeout(timer)
      settle()
      turning = [...(page.current?.querySelectorAll<HTMLElement>(TURNING) ?? [])]
      for (const word of turning) {
        const box = word.getBoundingClientRect()
        const wait = reach(box.left + box.width / 2, box.top + box.height / 2)
        word.style.transition = wait
          ? `color 300ms ${wait - 150}ms, background-color 300ms ${wait - 150}ms`
          : ""
      }
      timer = window.setTimeout(settle, 2600)
      setGround(now)
    }
    const detach = sand.attach(element, floor.current)
    const resize = new ResizeObserver(([entry]) =>
      sand.resize(entry.contentRect.width, entry.contentRect.height)
    )
    resize.observe(element)
    // Anything that moves the page moves the shapes with it.
    const wake = () => sand.wake()
    const layout = new ResizeObserver(wake)
    layout.observe(document.body)
    window.addEventListener("scroll", wake, { passive: true })
    return () => {
      window.clearTimeout(timer)
      settle()
      detach()
      resize.disconnect()
      layout.disconnect()
      window.removeEventListener("scroll", wake)
    }
  }, [sand])

  useEffect(() => {
    if (still) return
    let timer = 0
    const leave = () => {
      window.clearTimeout(timer)
      sand.push(null)
    }
    const move = (event: PointerEvent) => {
      sand.push(event.clientX, event.clientY, event.buttons ? 1.6 : 0.55)
      window.clearTimeout(timer)
      timer = window.setTimeout(leave, LOOK_MS)
    }
    window.addEventListener("pointermove", move, { passive: true })
    document.documentElement.addEventListener("pointerleave", leave)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener("pointermove", move)
      document.documentElement.removeEventListener("pointerleave", leave)
    }
  }, [sand, still])

  return (
    <SandContext value={sand}>
      <div ref={page} data-sand style={onPlate(ground)}>
        <div className="fixed inset-x-0 top-0 -z-10 h-lvh overflow-hidden" aria-hidden="true">
          <div ref={floor} className="absolute inset-0" style={{ backgroundColor: start }} />
          <canvas ref={canvas} className="absolute inset-0 h-full w-full" />
        </div>
        {children}
      </div>
    </SandContext>
  )
}
