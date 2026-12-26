import { useEffect, useRef, useState } from "react"

import type { MixSection } from "@/lib/api"

const SHOW_MS = 4600

/** Songs as a scan turns them up, one at a time; null between finds. Each stays for as
 * long as `play` takes, or a few seconds. */
export function useFinds(
  sections: MixSection[],
  play: (found: MixSection) => Promise<void>
): MixSection | null {
  // Whatever is there at the start was found before.
  const [known] = useState(() => new Set(sections.map((s) => s.track_id)))
  const [queue, setQueue] = useState<MixSection[]>([])
  const latest = useRef(sections)
  const playing = useRef(play)
  useEffect(() => {
    playing.current = play
  }, [play])

  useEffect(() => {
    latest.current = sections
    const fresh = sections.filter((s) => {
      if (known.has(s.track_id)) return false
      known.add(s.track_id)
      return true
    })
    if (fresh.length) setQueue((waiting) => [...waiting, ...fresh])
  }, [sections, known])

  const current = queue[0] ?? null
  useEffect(() => {
    if (!current) return
    let gone = false
    const now = latest.current.find((s) => s.track_id === current.track_id) ?? current
    const shown = new Promise((resolve) => window.setTimeout(resolve, SHOW_MS))
    void Promise.all([shown, playing.current(now)]).then(() => {
      if (gone) return
      // The scan can change its mind about a song that is still waiting.
      const kept = new Set(latest.current.map((s) => s.track_id))
      setQueue((waiting) => waiting.slice(1).filter((s) => kept.has(s.track_id)))
    })
    return () => {
      gone = true
    }
  }, [current])

  return current
}
