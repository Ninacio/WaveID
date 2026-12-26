import {
  createContext,
  useContext,
  useLayoutEffect,
  useMemo,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react"

type Theme = "dark" | "light"
/** "system" follows the computer. */
export type ThemeChoice = Theme | "system"

const STORAGE_KEY = "waveid.theme"

interface ThemeContextValue {
  /** What is on screen. */
  theme: Theme
  /** What was asked for. */
  choice: ThemeChoice
  setChoice: (choice: ThemeChoice) => void
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined)

function getInitialChoice(): ThemeChoice {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    return stored === "dark" || stored === "light" ? stored : "system"
  } catch {
    return "system"
  }
}

const light = window.matchMedia("(prefers-color-scheme: light)")
const onSystem = (listener: () => void) => {
  light.addEventListener("change", listener)
  return () => light.removeEventListener("change", listener)
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [choice, setChoice] = useState(getInitialChoice)
  const system: Theme = useSyncExternalStore(onSystem, () => light.matches) ? "light" : "dark"
  const theme = choice === "system" ? system : choice

  // Before paint, so a theme change can be captured as one frame.
  useLayoutEffect(() => {
    const root = document.documentElement
    root.classList.toggle("dark", theme === "dark")
    root.style.colorScheme = theme
  }, [theme])

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      choice,
      setChoice: (next) => {
        setChoice(next)
        try {
          // index.html reads this too, and follows the computer without it.
          if (next === "system") localStorage.removeItem(STORAGE_KEY)
          else localStorage.setItem(STORAGE_KEY, next)
        } catch {
          // Private windows may refuse; it still counts until the page is closed.
        }
      },
    }),
    [theme, choice]
  )

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext)
  if (!ctx) throw new Error("useTheme must be used within a ThemeProvider")
  return ctx
}
