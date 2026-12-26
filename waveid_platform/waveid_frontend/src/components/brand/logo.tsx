import { MARK, MARK_WIDTH } from "@/lib/mark"
import { cn } from "@/lib/utils"

/** A Chladni figure at its simplest: two waves crossing on a brass plate. */
export function WaveMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-8", className)} aria-hidden="true">
      <rect width="32" height="32" rx="4" className="fill-brass" />
      <path
        d={MARK}
        fill="none"
        strokeWidth={MARK_WIDTH}
        strokeLinecap="round"
        className="stroke-ink"
      />
    </svg>
  )
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("flex items-center gap-2.5", className)}>
      <WaveMark />
      <span className="display text-xl tracking-normal">WaveID</span>
    </span>
  )
}
