import { useEffect, useImperativeHandle, useRef, type Ref } from "react"

import { BRASS, type Figure, type Ground } from "@/lib/chladni"
import { useStillSand } from "@/lib/preferences"
import { Sand } from "@/lib/sand"
import { cn } from "@/lib/utils"

export interface PlateHandle {
  /** Throws the sand into the air. */
  scatter: () => void
  /** Call it when `level` starts to say something after a quiet spell. */
  wake: () => void
}

/** A live Chladni plate. Drag across it to disturb the sand. */
export function Plate({
  figure,
  ground = BRASS,
  grains = 9000,
  agitation = 0,
  level,
  playing = false,
  touch = true,
  settled = false,
  handle,
  className,
  children,
}: {
  figure: Figure
  ground?: Ground
  grains?: number
  /** 0: the sand lies on its figure. 1: it never settles. */
  agitation?: number
  /** Read on every frame while `playing`: how loud the sound is, 0 to 1. */
  level?: () => number
  playing?: boolean
  /** Whether the pointer moves the sand. */
  touch?: boolean
  /** The sand lies on its figure from the start, instead of running there. */
  settled?: boolean
  handle?: Ref<PlateHandle>
  className?: string
  children?: React.ReactNode
}) {
  const still = useStillSand()
  const canvas = useRef<HTMLCanvasElement>(null)
  const sand = useRef<Sand | null>(null)

  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const plate = new Sand(element, grains, still)
    sand.current = plate
    let lies = !settled
    const resize = new ResizeObserver(([entry]) => {
      plate.resize(entry.contentRect.width, entry.contentRect.height)
      if (lies) return
      lies = true
      plate.finish()
      plate.draw()
    })
    resize.observe(element)
    const seen = new IntersectionObserver(([entry]) => plate.setVisible(entry.isIntersecting))
    seen.observe(element)
    return () => {
      resize.disconnect()
      seen.disconnect()
      plate.stop()
      sand.current = null
    }
  }, [grains, still, settled])

  useImperativeHandle(
    handle,
    () => ({ scatter: () => sand.current?.scatter(), wake: () => sand.current?.wake() }),
    []
  )

  // Keyed by content: callers often build the figure while rendering.
  const shape = JSON.stringify(figure)
  useEffect(() => {
    sand.current?.setFigure(JSON.parse(shape) as Figure)
  }, [shape, grains, still, settled])

  useEffect(() => {
    const plate = sand.current
    if (!plate) return
    plate.color = ground.sand
    plate.agitation = agitation
    plate.level = playing && !still && level ? level : null
    plate.wake()
  }, [ground.sand, agitation, playing, level, grains, still, settled])

  const push = (event: React.PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    sand.current?.push(
      (event.clientX - box.left) / box.width,
      (event.clientY - box.top) / box.height,
      event.buttons ? 1.6 : 0.55
    )
  }

  return (
    <div
      className={cn("relative overflow-hidden", className)}
      style={{ backgroundColor: ground.plate, color: ground.sand }}
      onPointerMove={touch ? push : undefined}
      onPointerDown={touch ? push : undefined}
      onPointerLeave={touch ? () => sand.current?.push(null) : undefined}
    >
      <canvas ref={canvas} className="absolute inset-0 h-full w-full" aria-hidden="true" />
      {children}
    </div>
  )
}
