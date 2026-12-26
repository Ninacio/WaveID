import { useEffect, useRef } from "react"

import { drawPrint, figureFor, groundFor, type Ground } from "@/lib/chladni"
import { cn } from "@/lib/utils"

/** A track's own figure, printed still. Decoration only: the name is always beside it. */
export function Print({
  id,
  ground = groundFor(id),
  resolution = 96,
  className,
}: {
  id: string
  /** Its own colour, unless another is given. */
  ground?: Ground
  resolution?: number
  className?: string
}) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    if (canvas.current) drawPrint(canvas.current, figureFor(id), ground.sand, resolution)
  }, [id, ground.sand, resolution])

  return (
    <span
      className={cn(
        "relative block aspect-square shrink-0 overflow-hidden rounded-[3px]",
        className
      )}
      style={{ backgroundColor: ground.plate }}
      aria-hidden="true"
    >
      <canvas ref={canvas} className="absolute inset-[7%] h-[86%] w-[86%]" />
    </span>
  )
}
