import { flushSync } from "react-dom"
import { Moon, Sun } from "lucide-react"

import { Button } from "@/components/ui/button"
import { useTheme } from "@/components/theme/theme-provider"

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, toggleTheme } = useTheme()
  const label = `Switch to ${theme === "dark" ? "light" : "dark"} mode`

  /** The new theme spreads out from the button like a ripple. */
  const ripple = async (event: React.MouseEvent<HTMLButtonElement>) => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches
    if (!document.startViewTransition || calm) return toggleTheme()
    const box = event.currentTarget.getBoundingClientRect()
    const x = box.left + box.width / 2
    const y = box.top + box.height / 2
    const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
    const change = document.startViewTransition(() => flushSync(toggleTheme))
    try {
      await change.ready
    } catch {
      // The browser skipped the animation; the theme has changed all the same.
      return
    }
    document.documentElement.animate(
      { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
      {
        duration: 620,
        easing: "cubic-bezier(0.65, 0, 0.35, 1)",
        pseudoElement: "::view-transition-new(root)",
      }
    )
  }

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={(event) => void ripple(event)}
      aria-label={label}
      title={label}
      className={className}
    >
      <span key={theme} className="swap-in">
        {theme === "dark" ? <Sun /> : <Moon />}
      </span>
    </Button>
  )
}
