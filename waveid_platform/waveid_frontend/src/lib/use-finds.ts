import { useEffect, useRef, useState } from "react"

import type { MixResponse, MixSection } from "@/lib/api"
import { pairsIn, pairWith, type Pair } from "@/lib/pairs"

const SHOW_MS = 4600
/** How long the listener takes to notice that a second song is playing. */
const NOTICE_MS = 2300
/** How long both songs are shown together before the next find. */
const BOTH_MS = 6500

/** A song that a scan has just turned up. One that is mixed with a song shown before takes three
 * steps: it is noticed under the other, shown by itself, and then the two are shown together. */
export interface Find {
  song: MixSection
  step: "notice" | "song" | "both"
  /** The two of them; null for a song by itself. */
  pair: Pair | null
}

const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms))

/** Songs as a scan turns them up, one at a time; null between finds. Each stays for as
 * long as `play` takes, or a few seconds. `play` can ask whether any more are waiting. */
export function useFinds(
  scan: Pick<MixResponse, "sections" | "layers">,
  play: (found: MixSection, more: () => boolean) => Promise<void>
): Find | null {
  // Whatever is there at the start was found before.
  const [known] = useState(() => new Set(scan.sections.map((s) => s.track_id)))
  const [find, setFind] = useState<Find | null>(null)
  const latest = useRef(scan)
  const playing = useRef(play)
  const waiting = useRef<string[]>([])
  const shown = useRef(new Set<string>())
  const run = useRef<{ over: boolean } | null>(null)
  useEffect(() => {
    playing.current = play
  }, [play])

  useEffect(() => {
    latest.current = scan
    for (const { track_id } of scan.sections) {
      if (known.has(track_id)) continue
      known.add(track_id)
      waiting.current.push(track_id)
    }
    if (run.current || !waiting.current.length) return
    const own = { over: false }
    run.current = own
    const now = (id: string) => latest.current.sections.find((s) => s.track_id === id)
    const mixed = (id: string): Pair | null => {
      const pair = pairWith(id, pairsIn(latest.current), (other) => shown.current.has(other))
      if (!pair) return null
      // The one shown before stays on the left.
      const [a, b] = pair.songs
      return a.track_id === id ? { ...pair, songs: [b, a] } : pair
    }
    const showAll = async () => {
      let id
      while ((id = waiting.current.shift())) {
        // The scan can change its mind about a song that is still waiting.
        const song = now(id)
        if (!song) continue
        const before = mixed(id)
        if (before) {
          setFind({ song, step: "notice", pair: before })
          await wait(NOTICE_MS)
          if (own.over) return
        }
        setFind({ song, step: "song", pair: before })
        const more = () => waiting.current.length > 0
        await Promise.all([wait(SHOW_MS), playing.current(now(id) ?? song, more)])
        if (own.over) return
        shown.current.add(id)
        const pair = mixed(id)
        if (!pair) continue
        setFind({ song, step: "both", pair })
        await wait(BOTH_MS)
        if (own.over) return
      }
      run.current = null
      setFind(null)
    }
    void showAll()
  }, [scan, known])

  useEffect(
    () => () => {
      if (run.current) run.current.over = true
      run.current = null
    },
    []
  )

  return find
}
