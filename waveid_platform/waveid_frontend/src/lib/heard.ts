import type { MixSection } from "@/lib/api"
import type { Mood } from "@/lib/listener"

/** Two songs have to share this many seconds to count as playing at once. */
const TOGETHER = 4

function shared(a: MixSection, b: MixSection) {
  if (a.track_id === b.track_id) return 0
  return Math.min(a.query_end, b.query_end) - Math.max(a.query_start, b.query_start)
}

/** The song in `section`, and the one that plays over it for longest, if any, in the order they
 * come in. Songs that only might be there don't count. */
export function heardWith(section: MixSection, sections: MixSection[]): string[] {
  const first = section.track_id
  if (section.confidence_label === "low") return [first]
  let longest = TOGETHER
  let pair = [first]
  // A song can have grown since it was found.
  for (const own of [section, ...sections.filter((s) => s.track_id === first)]) {
    for (const other of sections) {
      if (other.confidence_label === "low" || shared(own, other) < longest) continue
      longest = shared(own, other)
      const early = other.query_start < own.query_start
      pair = early ? [other.track_id, first] : [first, other.track_id]
    }
  }
  return pair
}

/** The songs for the avatar to keep once a mix has been listened to: two that play at once,
 * or else the first it is surest of. */
export function heardInMix(sections: MixSection[]): string[] {
  for (const section of sections) {
    const songs = heardWith(section, sections)
    if (songs.length > 1) return songs
  }
  const best = ["high", "medium", "low"]
    .map((label) => sections.find((s) => s.confidence_label === label))
    .find(Boolean)
  return best ? [best.track_id] : []
}

/** How the avatar takes the songs of a clip. */
export function moodFor(sections: { confidence_label: string }[]): Mood {
  if (sections.some((s) => s.confidence_label === "high")) return "sure"
  return sections.length ? "unsure" : "nothing"
}
