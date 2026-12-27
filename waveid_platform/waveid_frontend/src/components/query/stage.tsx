import {
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  type ReactNode,
  type Ref,
  type RefObject,
} from "react"
import { createPortal } from "react-dom"

import { Backdrop, type Clearing } from "@/lib/backdrop"
import type { Figure, Ground } from "@/lib/chladni"
import type { SandSource } from "@/lib/flying-sand"
import { FOOT, Listener, plateSide, SPREAD, UNIT, type Mood } from "@/lib/listener"
import { useStillSand } from "@/lib/preferences"
import { useWide } from "@/lib/use-wide"
import { useTheme } from "@/components/theme/theme-provider"
import { cn } from "@/lib/utils"

/** How long the avatar keeps looking at a pointer that has stopped. */
const LOOK_MS = 2500
/** Sand on the page's own colour: the avatar takes the brighter of the two inks. */
const INK = {
  dark: { avatar: "#ffc629", sand: "#a9addc" },
  light: { avatar: "#1f3dff", sand: "#15143a" },
}

/** Where an element sits on the page, however far it is scrolled. */
function onPage(element: Element) {
  const box = element.getBoundingClientRect()
  return {
    x: box.left + window.scrollX,
    y: box.top + window.scrollY,
    width: box.width,
    height: box.height,
  }
}

/** The avatar, with a page of Chladni sand behind it. The avatar sits where this is
 * placed; the sand and its colour lie behind the whole page. */
export function Stage({
  figure,
  ground,
  beside = null,
  agitation,
  bpm,
  resting,
  mood,
  cups,
  heard,
  noticed = null,
  level,
  follow = null,
  hero,
  band,
  source,
  className,
  children,
}: {
  figure: Figure
  /** Colours the page; null leaves it as it is. */
  ground: Ground | null
  /** The colours of a second song, on the avatar's right. The avatar stands on the seam. */
  beside?: Ground | null
  /** How restless the sand is, 0 to 1. */
  agitation: number
  bpm: number | null
  /** The avatar has nothing left to listen to. */
  resting: boolean
  /** What the avatar makes of what it hears. */
  mood: Mood
  /** The figures on its headphones, left and right. */
  cups: [Figure, Figure]
  /** The avatar reacts whenever this becomes another song. */
  heard: string | null
  /** It turns to its right cup whenever this becomes another song: one that plays under the first. */
  noticed?: string | null
  /** How loud the sound playing is, 0 to 1. Without it the sand moves to the beat. */
  level: (() => number) | null
  /** How far through a beat that sound is, 0 to 1; null while it isn't clear. */
  follow?: (() => number | null) | null
  /** Holds the avatar, and everything marked `data-clear`, which sand keeps off. */
  hero: RefObject<HTMLElement | null>
  /** Ends the sand and colour below `hero` instead of at the foot of the window. */
  band: boolean
  /** Gets the sand of the avatar, for it to fly elsewhere. */
  source?: Ref<SandSource>
  className?: string
  /** Shown at the avatar's chest. */
  children?: ReactNode
}) {
  const still = useStillSand()
  const { theme } = useTheme()
  const face = useRef<HTMLCanvasElement>(null)
  const floor = useRef<HTMLCanvasElement>(null)
  const avatar = useRef<Listener | null>(null)
  const sand = useRef<Backdrop | null>(null)
  const wide = useWide()
  const reaching = !!noticed || mood === "unsure"
  const [box, setBox] = useState({ x: 0, y: 0, top: 0, bottom: 0, width: 1 })

  // The colour before this one stays underneath while the new one spreads.
  const colour = ground?.plate ?? "var(--background)"
  const [colours, setColours] = useState({ now: colour, before: colour })
  if (colours.now !== colour) setColours({ now: colour, before: colours.now })

  useEffect(() => {
    if (!face.current || !floor.current) return
    // A larger avatar needs more sand to look as solid.
    const size = plateSide(face.current.clientWidth, face.current.clientHeight)
    const dense = Math.min(38000, Math.max(20000, 20000 * (size / 448) ** 1.6))
    const listener = new Listener(face.current, Math.round(dense), still, true)
    const area = window.innerWidth * window.innerHeight
    const grains = Math.round(Math.min(30000, Math.max(9000, area / 34)))
    const backdrop = new Backdrop(floor.current, grains, still)
    avatar.current = listener
    sand.current = backdrop
    const resize = new ResizeObserver((entries) => {
      for (const { target, contentRect } of entries) {
        const own = target === face.current ? listener : backdrop
        own.resize(contentRect.width, contentRect.height)
      }
    })
    resize.observe(face.current)
    resize.observe(floor.current)
    const seen = new IntersectionObserver((entries) => {
      for (const { target, isIntersecting } of entries) {
        const own = target === face.current ? listener : backdrop
        own.setVisible(isIntersecting)
      }
    })
    seen.observe(face.current)
    seen.observe(floor.current)
    return () => {
      resize.disconnect()
      seen.disconnect()
      listener.stop()
      backdrop.stop()
      avatar.current = null
      sand.current = null
    }
  }, [still])

  // Set once: songs ask for sand while this is being drawn again.
  useImperativeHandle(
    source,
    () => (count) => {
      const box = face.current?.getBoundingClientRect()
      if (!box || !avatar.current) return []
      return avatar.current
        .sample(count)
        .map(({ x, y }) => ({ x: box.x + x * box.width, y: box.y + y * box.height }))
    },
    []
  )

  // Keep the sand off the avatar and off anything to be read, wherever they move.
  useEffect(() => {
    const top = hero.current
    if (!top) return
    const measure = () => {
      const canvas = face.current
      if (!canvas) return
      const at = onPage(canvas)
      const size = plateSide(at.width, at.height) * UNIT
      const x = at.x + at.width / 2
      const neck = at.y + at.height - FOOT * size
      const clearings: Clearing[] = [
        {
          x: x - 0.6 * size,
          y: neck - 1.12 * size,
          width: 1.2 * size,
          height: 1.2 * size,
          oval: true,
        },
        { x: x - 0.62 * size, y: neck - 0.1 * size, width: 1.24 * size, height: size, oval: true },
      ]
      if (reaching) {
        // Room for the hand at its cup, and for the arm that comes up to it.
        const [hand, arm] = [0.5 * size, 0.62 * size]
        clearings.push(
          { x: x + 0.27 * size, y: neck - 0.75 * size, width: hand, height: hand, oval: true },
          { x: x + 0.4 * size, y: neck - 0.18 * size, width: arm, height: arm, oval: true }
        )
      }
      for (const element of top.querySelectorAll("[data-clear]")) {
        clearings.push(onPage(element))
        // A headline can change width without anything else moving.
        if (!watched.has(element)) resize.observe(element)
        watched.add(element)
      }
      sand.current?.clear(clearings)
      const whole = onPage(top)
      const next = {
        x,
        y: neck - 0.45 * size,
        // Text above the avatar stays on one colour.
        top: wide ? 0 : at.y,
        bottom: whole.y + whole.height,
        width: floor.current?.clientWidth || 1,
      }
      const keys = ["x", "y", "top", "bottom", "width"] as const
      setBox((now) => (keys.every((key) => now[key] === next[key]) ? now : next))
    }
    const watched = new WeakSet<Element>()
    const resize = new ResizeObserver(measure)
    measure()
    resize.observe(document.body)
    resize.observe(top)
    if (face.current) resize.observe(face.current)
    // Song names and buttons come and go without the page changing size.
    const change = new MutationObserver(measure)
    change.observe(top, { childList: true, characterData: true, subtree: true })
    return () => {
      resize.disconnect()
      change.disconnect()
    }
  }, [hero, still, wide, reaching])

  useEffect(() => {
    const ink = ground ? { avatar: ground.sand, sand: ground.sand } : INK[theme]
    if (avatar.current) {
      avatar.current.color = ink.avatar
      avatar.current.beside = beside && { color: beside.sand, left: 0.5, top: 0 }
      avatar.current.bpm = bpm
      avatar.current.resting = resting
      avatar.current.follow = follow
      avatar.current.mood = mood
      avatar.current.wake()
    }
    if (sand.current) {
      sand.current.color = ink.sand
      const tall = floor.current?.clientHeight || 1
      sand.current.beside = beside && {
        color: beside.sand,
        left: box.x / box.width,
        top: box.top / tall,
      }
      sand.current.agitation = agitation
      const pulse = avatar.current?.pulse ?? null
      // Music is loud nearly all the time, so its beat decides when the sand jumps.
      const both = level && pulse && follow ? () => level() * (0.3 + 0.9 * pulse()) : level
      sand.current.level = still ? null : (both ?? pulse)
      sand.current.wake()
    }
  }, [ground, beside, box, theme, bpm, resting, mood, agitation, level, follow, still])

  // Keyed by content: callers often build the figure while rendering.
  const shape = JSON.stringify(figure)
  useEffect(() => {
    sand.current?.setFigure(JSON.parse(shape) as Figure)
  }, [shape, still])
  const worn = JSON.stringify(cups)
  useEffect(() => {
    avatar.current?.showOnCups(...(JSON.parse(worn) as [Figure, Figure]))
  }, [worn, still])

  useEffect(() => {
    if (!heard || !face.current || !floor.current) return
    const at = onPage(face.current)
    const page = onPage(floor.current)
    avatar.current?.react()
    sand.current?.burst((at.x + at.width / 2) / page.width, (at.y + at.height * 0.45) / page.height)
  }, [heard])
  useEffect(() => {
    if (noticed) avatar.current?.notice()
  }, [noticed])

  useEffect(() => {
    if (still) return
    let timer = 0
    const leave = () => {
      window.clearTimeout(timer)
      avatar.current?.look(0, 0)
      avatar.current?.push(null)
      sand.current?.push(null)
    }
    const move = (event: PointerEvent) => {
      if (!face.current || !floor.current) return
      const force = event.buttons ? 1.6 : 0.55
      const at = face.current.getBoundingClientRect()
      const size = plateSide(at.width, at.height)
      const x = (event.clientX - at.left) / at.width
      const y = (event.clientY - at.top) / at.height
      avatar.current?.look(((x - 0.5) * at.width) / size, ((y - 0.45) * at.height) / size)
      if (x > 0 && x < 1 && y > 0 && y < 1) avatar.current?.push(x, y, force)
      else avatar.current?.push(null)
      const page = floor.current.getBoundingClientRect()
      const down = (event.clientY - page.top) / page.height
      if (down < 1) sand.current?.push((event.clientX - page.left) / page.width, down, force)
      else sand.current?.push(null)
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
  }, [still])

  // Colour covers the window, or stops with the band; sand is never taller than either.
  const reach = band ? { height: box.bottom } : undefined

  return (
    <div className={cn("@container-size relative", className)}>
      <canvas
        ref={face}
        className="pointer-events-none absolute inset-y-0 left-1/2 h-full -translate-x-1/2 [--plate:calc(100cqw+2rem)] lg:[--plate:calc(100cqw+4rem)]"
        // Wide enough for the sound to fade out by itself. Pages clip what is off screen.
        style={{ width: `max(var(--plate), ${SPREAD} * min(var(--plate), 100cqh))` }}
        aria-hidden="true"
      />
      <div className="absolute inset-x-0 bottom-3 flex justify-center">{children}</div>
      {createPortal(
        <div
          className={cn(
            "inset-x-0 top-0 -z-10 overflow-hidden",
            band ? "absolute" : "fixed bottom-0"
          )}
          style={{ ...reach, backgroundColor: colours.before }}
          aria-hidden="true"
        >
          <span
            key={colours.now}
            className="plate-spread absolute inset-0"
            style={
              {
                backgroundColor: colours.now,
                "--from": `${box.x}px ${box.y}px`,
              } as React.CSSProperties
            }
          />
          {beside && (
            <span
              className="absolute right-0 bottom-0 overflow-hidden"
              style={{ left: box.x, top: box.top }}
            >
              <span
                key={beside.plate}
                className="plate-spread absolute inset-0"
                style={
                  {
                    backgroundColor: beside.plate,
                    "--from": `0px ${box.y - box.top}px`,
                  } as React.CSSProperties
                }
              />
            </span>
          )}
        </div>,
        document.body
      )}
      {createPortal(
        <canvas
          ref={floor}
          className={cn(
            "pointer-events-none absolute inset-x-0 top-0 -z-10 w-full transition-opacity duration-300 [image-rendering:pixelated]",
            !band && "h-svh",
            !(band && ground) && "mask-b-from-80%",
            ground ? "opacity-70" : "opacity-45"
          )}
          style={reach}
          aria-hidden="true"
        />,
        document.body
      )}
    </div>
  )
}
