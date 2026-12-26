import { useState } from "react"

import { cn } from "@/lib/utils"

const BARS = 41

/** A slider drawn as sound: the bars swell around the handle. */
export function WaveSlider({
  label,
  value,
  min,
  max,
  step,
  origin = min,
  display,
  onChange,
}: {
  label: string
  value: number
  min: number
  max: number
  step: number
  /** Where "unchanged" sits; the bars fill from here. */
  origin?: number
  display: string
  onChange: (value: number) => void
}) {
  const [held, setHeld] = useState(false)
  const share = (number: number) => ((number - min) / (max - min)) * (BARS - 1)
  const at = share(value)
  const from = Math.min(at, share(origin))
  const to = Math.max(at, share(origin))

  return (
    <label className="block">
      <span className="flex items-baseline justify-between gap-3">
        <span className="font-medium">{label}</span>
        <span key={display} className="swap-in font-medium">
          {display}
        </span>
      </span>
      <span className="relative mt-2 block h-14 rounded-md has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-4 has-[:focus-visible]:outline-current">
        <span className="absolute inset-0 flex items-center justify-between" aria-hidden="true">
          {Array.from({ length: BARS }, (_, bar) => {
            const near = Math.exp(-((bar - at) ** 2) / (held ? 14 : 7))
            const ripple = held
              ? 0.1 * Math.cos((bar - at) * 1.3) * Math.exp(-Math.abs(bar - at) / 9)
              : 0
            const on = bar >= Math.round(from) && bar <= Math.round(to)
            return (
              <span
                key={bar}
                className={cn(
                  "w-[1.3%] min-w-[2px] rounded-full bg-current transition-[height,opacity] duration-200 ease-(--ease-spring)",
                  on ? "opacity-100" : "opacity-35"
                )}
                style={{ height: `${Math.min(100, 20 + (near + ripple) * 80)}%` }}
              />
            )
          })}
        </span>
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          aria-valuetext={display}
          onChange={(event) => onChange(Number(event.target.value))}
          onPointerDown={() => setHeld(true)}
          onPointerUp={() => setHeld(false)}
          onPointerCancel={() => setHeld(false)}
          className="absolute inset-0 h-full w-full cursor-grab opacity-0 active:cursor-grabbing"
        />
      </span>
    </label>
  )
}
