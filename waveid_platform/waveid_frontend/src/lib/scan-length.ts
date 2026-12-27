/** How long a clip has to be to be scanned for songs part by part, in seconds. */

type Label = "high" | "medium" | "low"

/** Clips at least this long may hold more than one song, so they are always scanned. */
export const MIX_SECONDS = 20
/** The shortest worth scanning. In a set, one part can be clear when the whole isn't. */
export const SHORTEST_SCAN = 9
/** What a song needs that a set plays over another beat: only its voice is left to go by. */
export const SET_SECONDS = 45

/** A short clip that is surely one song has its answer already. */
export function needsScan(duration: number, label: Label | undefined): boolean {
  if (duration >= MIX_SECONDS) return true
  return duration >= SHORTEST_SCAN && label !== undefined && label !== "high"
}
