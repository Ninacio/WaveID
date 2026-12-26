import type { ReactNode } from "react"

import { figureFor } from "@/lib/chladni"
import { Plate } from "@/components/lab/plate"

/** Loose sand: there is nothing here to form a figure yet. */
export function EmptyState({
  title,
  description,
  action,
}: {
  title: string
  description?: string
  action?: ReactNode
}) {
  return (
    <Plate
      figure={figureFor(title)}
      grains={2400}
      agitation={0.85}
      className="rounded-xl px-6 py-16 text-center"
    >
      <div className="relative mx-auto flex max-w-md flex-col items-center gap-4">
        <div className="space-y-1.5 rounded-lg bg-brass px-5 py-3">
          <p className="text-xl font-semibold">{title}</p>
          {description && <p>{description}</p>}
        </div>
        {action}
      </div>
    </Plate>
  )
}
