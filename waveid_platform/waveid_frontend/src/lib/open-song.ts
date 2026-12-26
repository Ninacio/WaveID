import { useCallback } from "react"
import { useReducedMotion } from "framer-motion"
import { useNavigate } from "react-router-dom"

/** Moves between the crate and a song's page with the record itself: its sleeve, its vinyl
 * and its name travel from one to the other. Both mark them with `data-travels`. */

/** Longer than this for the other page to appear, and it changes without the way there. */
const WAIT_MS = 900

const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms))

/** Whether a song's page was opened from the crate, for its way back. */
export const FROM_CRATE = { crate: true }

/** Whether a record is on its way, so that what it lands on doesn't fade in as well. */
export const isTravelling = () => "travelling" in document.documentElement.dataset

export function useTravel() {
  const navigate = useNavigate()
  const reduced = useReducedMotion()
  return useCallback(
    (to: string, state?: object) => {
      const go = () => void navigate(to, { state })
      if (reduced || !document.startViewTransition) return go()
      const root = document.documentElement
      root.dataset.travelling = ""
      const change = document.startViewTransition(async () => {
        const before = document.querySelector("[data-travels=sleeve]")
        go()
        // Frames don't run while the page changes, so this can't wait for one.
        for (const end = performance.now() + WAIT_MS; performance.now() < end; await wait(10)) {
          const sleeve = document.querySelector("[data-travels=sleeve]")
          if (sleeve && sleeve !== before) break
        }
      })
      // Also when it is skipped, as in a hidden window: the page has changed all the same.
      change.ready.catch(() => undefined)
      change.finished.catch(() => undefined).finally(() => delete root.dataset.travelling)
    },
    [navigate, reduced]
  )
}

/** A click that should open a new tab or window is left to the browser. */
export const isPlainClick = (event: React.MouseEvent) =>
  event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey
