import type { MixSection, QueryMatch } from "@/lib/api"
import type { Part } from "@/lib/compare-audio"
import type { Place } from "@/lib/listen-along"
import { longestStraight } from "@/lib/straight"
import { trackOffset } from "@/lib/verdict"

/** The most of a clip to compare at once: five minutes of sound is already 200 MB. */
const LONGEST = 300

/** Where a song found in a mix lies in its track. Of one that jumps about in it, the longest
 * stretch that can be played in step. */
export function sectionPart(section: MixSection): Part {
  const straight = longestStraight(section.parts ?? [])
  if (straight) {
    const seconds = Math.min(straight.seconds, LONGEST)
    return { track_id: section.track_id, ...straight, seconds }
  }
  const seconds = Math.max(0.1, section.query_end - section.query_start)
  let { rate } = section
  let start = section.ref_start
  if (start <= 0) {
    // The server never gives a start before the track's own, so count back from the end.
    start = Math.min(0, section.ref_end - seconds * rate)
    if (start < -30) start = 0
  } else {
    // Over minutes a tiny error in speed adds up; both ends together say it better.
    const whole = (section.ref_end - section.ref_start) / seconds
    if (Math.abs(whole / rate - 1) < 0.01) rate = whole
  }
  const { track_id, query_start: from } = section
  return { track_id, from, seconds: Math.min(seconds, LONGEST), start, rate }
}

/** Where a clip that is one song lies in its track. */
export function matchPart(match: QueryMatch, duration: number): Part {
  const rate = match.position?.rate ?? 1
  // Of a very long clip, take it from where the two first resemble each other.
  const first = Math.min(...match.segments.map((s) => s.query_start), duration)
  const from = duration <= LONGEST ? 0 : Math.max(0, Math.min(first, duration - LONGEST))
  return {
    track_id: match.track_id,
    from,
    seconds: Math.min(duration, LONGEST),
    start: (trackOffset(match) ?? 0) + from * rate,
    rate,
  }
}

/** The clip can begin before the track does; nothing can be heard of that part. */
export function withinTrack(place: Place): Place {
  const early = Math.max(0, -place.start / place.rate)
  return { ...place, from: place.from + early, start: place.start + early * place.rate }
}

/** Every stretch over which a section's song runs at one speed. */
export function placesOf(section: MixSection): Place[] {
  if (section.parts?.length) {
    return section.parts.map(({ query_start, query_end, ref_start, rate, fit }) =>
      withinTrack({ from: query_start, to: query_end, start: ref_start, rate, fit })
    )
  }
  const { from, seconds, start, rate } = sectionPart(section)
  return [withinTrack({ from, to: from + seconds, start, rate, fit: section.fit })]
}
