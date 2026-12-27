import { useId } from "react"

import { BAND, BAND_WIDTH, CUPS, GAP, HEAD, NECK_AT, SHOULDERS, TILT } from "@/lib/mark"
import { cn } from "@/lib/utils"

/** The listener. Its headphones take the main colour of the page, the rest the colour of the text. */
export function WaveMark({ className }: { className?: string }) {
  const id = useId()
  return (
    <svg viewBox="0 0 32 32" className={cn("size-10", className)} aria-hidden="true">
      <mask id={id} maskUnits="userSpaceOnUse" x="0" y="0" width="32" height="32">
        <path d="M0 0H32V32H0Z" fill="#fff" />
        <g stroke="#000">
          <path d={CUPS} strokeWidth={2 * GAP} />
          <path d={BAND} fill="none" strokeWidth={BAND_WIDTH + 2 * GAP} />
        </g>
      </mask>
      <path d={SHOULDERS} className="fill-current" />
      <g
        className="mark-head"
        style={{ rotate: `${TILT}deg`, transformOrigin: `${NECK_AT[0]}px ${NECK_AT[1]}px` }}
      >
        <path d={HEAD} mask={`url(#${id})`} className="fill-current" />
        <path d={BAND} fill="none" strokeWidth={BAND_WIDTH} className="stroke-primary" />
        <path d={CUPS} fillRule="evenodd" className="fill-primary" />
      </g>
    </svg>
  )
}

export function Logo({ className }: { className?: string }) {
  return (
    <span className={cn("group/logo flex items-center gap-2", className)}>
      <WaveMark />
      <span className="display text-xl tracking-normal">WaveID</span>
    </span>
  )
}
