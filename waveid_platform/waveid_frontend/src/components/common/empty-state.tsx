import type { ReactNode } from "react"

import { BRASS } from "@/lib/chladni"
import type { Mood } from "@/lib/listener"
import { Avatar } from "@/components/lab/avatar"

/** Nothing to show: the avatar waits to hear something, or has slipped a cup off its ear. */
export function EmptyState({
  title,
  description,
  mood = "nothing",
  action,
}: {
  title: string
  description?: string
  mood?: Mood
  action?: ReactNode
}) {
  return (
    <div
      className="grid items-center gap-x-10 overflow-hidden rounded-xl px-6 pt-8 sm:grid-cols-[minmax(0,1fr)_minmax(0,24rem)] sm:px-12 sm:pt-6"
      style={{ backgroundColor: BRASS.plate, color: BRASS.sand }}
    >
      <div className="space-y-5 sm:py-10">
        <div className="space-y-2">
          <p className="display text-3xl sm:text-4xl">{title}</p>
          {description && <p className="max-w-[45ch] text-lg">{description}</p>}
        </div>
        {action}
      </div>
      <Avatar mood={mood} color={BRASS.sand} className="h-64 w-full sm:h-80" />
    </div>
  )
}
