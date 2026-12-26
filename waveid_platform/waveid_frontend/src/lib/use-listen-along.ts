import { useEffect, useState, useSyncExternalStore } from "react"

import { ListenAlong, wantsSound, type Listening } from "@/lib/listen-along"

const silent = () => () => undefined

/** One player for each clip being checked, if one is wanted. It starts by itself if sound was on last time. */
export function useListenAlong(file: File, wanted: boolean): ListenAlong | null {
  const [player, setPlayer] = useState<ListenAlong | null>(null)
  useEffect(() => {
    if (!wanted) return
    const own = new ListenAlong(file)
    setPlayer(own)
    if (wantsSound()) void own.start()
    return () => own.dispose()
  }, [file, wanted])
  return wanted ? player : null
}

export function useListening<K extends keyof Listening>(
  player: ListenAlong | null,
  key: K
): Listening[K] | undefined {
  return useSyncExternalStore(player?.subscribe ?? silent, () => player?.state[key])
}
