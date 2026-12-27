import { useSyncExternalStore } from "react"

const query = matchMedia("(min-width: 48rem)")

const subscribe = (listener: () => void) => {
  query.addEventListener("change", listener)
  return () => query.removeEventListener("change", listener)
}

/** Whether the avatar stands beside the text rather than below it. */
export const useWide = () => useSyncExternalStore(subscribe, () => query.matches)
