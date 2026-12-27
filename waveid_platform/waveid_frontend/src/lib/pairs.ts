import type { MixResponse, MixSection } from "@/lib/api"

/** Two songs have to share this many seconds to count as mixed together. A DJ who only changes
 * from one to the other is done sooner. */
export const TOGETHER_SECONDS = 12

/** Two songs that play at once, in the order they come in. */
export interface Pair {
  songs: [MixSection, MixSection]
  /** When both are heard, in seconds of the clip. */
  from: number
  to: number
  /** The song that gives the beat, and the one whose singing is heard over it; null where that
   * isn't clear. */
  beat: string | null
  voice: string | null
}

type Scan = Pick<MixResponse, "sections" | "layers">

/** Every two songs of a clip that are mixed together. Songs that only might be there don't
 * count. */
export function pairsIn({ sections, layers = [] }: Scan): Pair[] {
  const sure = sections.filter((s) => s.confidence_label !== "low")
  return sure.flatMap((one, i) =>
    sure.slice(i + 1).flatMap((other): Pair[] => {
      const from = Math.max(one.query_start, other.query_start)
      const to = Math.min(one.query_end, other.query_end)
      if (one.track_id === other.track_id || to - from < TOGETHER_SECONDS) return []
      const layer = layers.find(
        ({ track_ids, query_start, query_end }) =>
          track_ids.includes(one.track_id) &&
          track_ids.includes(other.track_id) &&
          query_start < to &&
          query_end > from
      )
      const songs: Pair["songs"] =
        other.query_start < one.query_start ? [other, one] : [one, other]
      return [{ songs, from, to, beat: layer?.beat ?? null, voice: layer?.voice ?? null }]
    })
  )
}

/** The pair that holds a song for longest, out of those whose other song passes. */
export function pairWith(id: string, pairs: Pair[], passes: (other: string) => boolean) {
  return longest(
    pairs.filter(({ songs: [a, b] }) =>
      a.track_id === id ? passes(b.track_id) : b.track_id === id && passes(a.track_id)
    )
  )
}

/** The two that are mixed together for longest. */
export function longest(pairs: Pair[]): Pair | null {
  return pairs.reduce<Pair | null>(
    (best, pair) => (best && best.to - best.from >= pair.to - pair.from ? best : pair),
    null
  )
}

/** What each of the two gives the mix, in the order of `songs`; null where that isn't clear. */
export function rolesIn({ songs, beat, voice }: Pair): ("beat" | "vocals" | null)[] {
  return songs.map(({ track_id }) =>
    track_id === beat ? "beat" : track_id === voice ? "vocals" : null
  )
}

/** The mix in a sentence. */
export function mixWords(pair: Pair, called: (song: MixSection) => string): string {
  const { songs, beat, voice } = pair
  const [first, second] = songs
  if (!beat) return `${called(first)} and ${called(second)} play at the same time.`
  const [under, over] = first.track_id === beat ? [first, second] : [second, first]
  const top = voice === over.track_id ? `The vocals of ${called(over)}` : called(over)
  return `${top} over the beat of ${called(under)}.`
}
