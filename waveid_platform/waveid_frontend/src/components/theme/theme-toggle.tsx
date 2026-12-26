import { Moon, Sun } from "lucide-react"

import { spreadTheme } from "@/lib/spread-theme"
import { Button } from "@/components/ui/button"
import { useTheme } from "@/components/theme/theme-provider"

export function ThemeToggle({ className }: { className?: string }) {
  const { theme, setChoice } = useTheme()
  const other = theme === "dark" ? "light" : "dark"
  const label = `Switch to ${other} mode`

  return (
    <Button
      variant="ghost"
      size="icon"
      onClick={(event) => void spreadTheme(event.currentTarget, () => setChoice(other))}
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
