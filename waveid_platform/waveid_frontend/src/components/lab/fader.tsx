import { useState } from "react"

import { cn } from "@/lib/utils"

const BARS = 25

/** A column of bars, filled up to a share of its height. */
export function Meter({ share, swell = 0 }: { share: number; swell?: number }) {
  const at = share * (BARS - 1)
  return (
    <span
      className="absolute inset-0 flex flex-col-reverse items-center justify-between py-2.5"
      aria-hidden="true"
    >
      {Array.from({ length: BARS }, (_, bar) => (
        <span
          key={bar}
          className={cn(
            "h-[3px] rounded-full transition-[width,background-color] duration-200 ease-(--ease-spring)",
            share > 0 && bar <= Math.round(at) ? "bg-primary" : "bg-input"
          )}
          style={{ width: `${38 + 62 * swell * Math.exp(-((bar - at) ** 2) / 9)}%` }}
        />
      ))}
    </span>
  )
}

/** An upright slider, as on a mixing desk. The bars swell around its cap. */
export function Fader({
  label,
  value,
  step,
  display,
  mark,
  onChange,
}: {
  label: string
  /** 0 to 100. */
  value: number
  step: number
  /** The value in words, for those who can't see the fader. */
  display: string
  /** A value to point out beside the fader. */
  mark?: number
  onChange: (value: number) => void
}) {
  const [held, setHeld] = useState(false)
  // The cap stays within the fader, so it travels a cap's height less.
  const place = (number: number) => `calc((100% - 1.5rem) * ${number / 100})`
  return (
    <span className="relative block h-56 w-20 rounded-md has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-4 has-[:focus-visible]:outline-ring">
      <Meter share={value / 100} swell={held ? 1 : 0.6} />
      {mark !== undefined && (
        <span
          className="absolute -left-2 h-6 w-1.5 before:absolute before:top-1/2 before:h-0.5 before:w-full before:-translate-y-1/2 before:rounded-full before:bg-muted-foreground"
          style={{ bottom: place(mark) }}
          aria-hidden="true"
        />
      )}
      <span
        className={cn(
          "absolute inset-x-1 flex h-6 items-center rounded-md bg-brass px-2 shadow-md shadow-ink/25 transition-[scale] duration-200 ease-(--ease-spring) before:h-0.5 before:w-full before:rounded-full before:bg-ink",
          held && "scale-108"
        )}
        style={{ bottom: place(value) }}
        aria-hidden="true"
      />
      <input
        type="range"
        min={0}
        max={100}
        step={step}
        value={value}
        aria-label={label}
        aria-orientation="vertical"
        aria-valuetext={display}
        onChange={(event) => onChange(Number(event.target.value))}
        onPointerDown={() => setHeld(true)}
        onPointerUp={() => setHeld(false)}
        onPointerCancel={() => setHeld(false)}
        className="fader-range absolute inset-0 h-full w-full cursor-grab opacity-0 active:cursor-grabbing"
      />
    </span>
  )
}
