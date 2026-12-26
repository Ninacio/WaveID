import { useSyncExternalStore } from "react"
import { useReducedMotion } from "framer-motion"

/** What Settings changes for the whole app. Kept in this browser, and shared by its tabs. */

class Preference {
  private key: string
  private first: number
  private most: number
  private now: number
  private listeners = new Set<() => void>()

  constructor(key: string, first: number, most: number) {
    this.key = key
    this.first = first
    this.most = most
    this.now = this.read()
    window.addEventListener("storage", (event) => {
      // Null when another tab clears everything.
      if (event.key === key || event.key === null) this.change(this.read())
    })
  }

  get = () => this.now

  set(value: number) {
    this.change(value)
    try {
      localStorage.setItem(this.key, String(value))
    } catch {
      // Private windows may refuse; it still counts until the page is closed.
    }
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private read() {
    try {
      const stored = localStorage.getItem(this.key)
      const value = stored === null ? NaN : Number(stored)
      return value >= 0 && value <= this.most ? value : this.first
    } catch {
      return this.first
    }
  }

  private change(value: number) {
    if (value === this.now) return
    this.now = value
    this.listeners.forEach((listener) => listener())
  }
}

/** Of everything the app plays, 0 to 100. */
export const volume = new Preference("waveid.volume", 100, 100)
/** How much the sand moves, 0 to 100. It was designed at 50. */
export const liveliness = new Preference("waveid.sand", 50, 100)

export function usePreference(preference: Preference): number {
  return useSyncExternalStore(preference.subscribe, preference.get)
}

/** How many times as far as designed the sand moves. */
export function sandStrength(): number {
  const share = liveliness.get() / 50
  return share <= 1 ? share : 1 + (share - 1) * 1.4
}

/** Whether sand should lie where it ends up, without the way there. */
export function useStillSand(): boolean {
  const reduced = useReducedMotion() ?? false
  return usePreference(liveliness) === 0 || reduced
}
