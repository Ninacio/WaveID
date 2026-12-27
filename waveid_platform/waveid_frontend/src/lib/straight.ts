import type { SteadyPart } from "@/lib/api"

/** Seconds that a song may be from where the part before would have it. A bent tempo stays
 * below this; a phrase that starts over does not. */
const JUMP = 1

/** A DJ may hold a few seconds of a song by starting them over, so that no one line through
 * the track fits all of it. Gives the longest stretch without a jump, or null if the song
 * never jumps. */
export function longestStraight(parts: SteadyPart[]) {
  const runs: SteadyPart[][] = []
  for (const part of parts) {
    const before = runs.at(-1)?.at(-1)
    const there = before && before.ref_start + (part.query_start - before.query_start) * before.rate
    if (there !== undefined && Math.abs(part.ref_start - there) < JUMP) runs.at(-1)!.push(part)
    else runs.push([part])
  }
  if (runs.length < 2) return null
  const [best] = runs
    .map((run) => {
      const first = run[0]
      const last = run[run.length - 1]
      const seconds = last.query_end - first.query_start
      const end = last.ref_start + (last.query_end - last.query_start) * last.rate
      const rate = (end - first.ref_start) / seconds
      return { from: first.query_start, seconds, start: first.ref_start, rate }
    })
    .sort((a, b) => b.seconds - a.seconds)
  return best
}
