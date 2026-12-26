import { useId, type ReactNode } from "react"
import { motion } from "framer-motion"

import { cn } from "@/lib/utils"

/** A row of choices whose marker slides to the one picked. */
export function Segmented<T extends string>({
  label,
  value,
  onChange,
  options,
  className,
}: {
  label: string
  value: T
  onChange: (value: T) => void
  options: { value: T; label: ReactNode }[]
  className?: string
}) {
  const name = useId()
  return (
    <div
      role="radiogroup"
      aria-label={label}
      className={cn("inline-flex rounded-full bg-secondary p-1", className)}
    >
      {options.map((option) => {
        const picked = option.value === value
        return (
          <label
            key={option.value}
            className={cn(
              "relative flex cursor-pointer items-center gap-2 rounded-full px-4 py-1.5 text-sm font-medium whitespace-nowrap transition-colors [&_svg]:size-4",
              "has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ring",
              picked ? "text-foreground" : "text-muted-foreground hover:text-foreground"
            )}
          >
            <input
              type="radio"
              name={name}
              checked={picked}
              onChange={() => onChange(option.value)}
              className="sr-only"
            />
            {picked && (
              <motion.span
                layoutId={name}
                transition={{ type: "spring", stiffness: 480, damping: 36 }}
                className="absolute inset-0 rounded-full bg-card shadow-sm shadow-ink/10"
              />
            )}
            <span className="relative flex items-center gap-2">{option.label}</span>
          </label>
        )
      })}
    </div>
  )
}
