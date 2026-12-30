import type { MixResponse, MixSection } from "@/lib/api"

/** How much of a clip the songs found in it take up. Songs that play at once each count in
 * full, so together they can make up more than the whole. */
export interface Coverage {
  /** In the order they come in, each song once. */
  songs: SongShare[]
  /** The part with at least one song that isn't just a guess, in whole percent. */
  identified: number
  /** The rest, so that the two always make 100. */
  unidentified: number
  /** Whether the shares add up to more than what was identified. */
  overlaps: boolean
  /** Whether the clip was heard to its end. If not, the shares are of the part that was. */
  whole: boolean
}

export interface SongShare {
  /** Where the song is first heard. */
  section: MixSection
  /** In whole percent; 0 stands for less than half of one. */
  percent: number
  /** False for a song that may be there by chance. It doesn't count as identified. */
  counted: boolean
  /** Whether it plays at several places, which the share is the sum of. */
  returns: boolean
}

/** The seconds from 0 to `end` that at least one of `sections` takes up. */
function covered(sections: MixSection[], end: number): number {
  let seconds = 0
  let at = 0
  for (const s of sections.toSorted((a, b) => a.query_start - b.query_start)) {
    const to = Math.min(s.query_end, end)
    seconds += Math.max(0, to - Math.max(at, s.query_start))
    at = Math.max(at, to)
  }
  return seconds
}

/** Rounded, but never up to all of it while a second or more is left. */
function inPercent(seconds: number, all: number): number {
  return all - seconds < 1 ? 100 : Math.min(99, Math.round((seconds / all) * 100))
}

const isSure = (section: MixSection) => section.confidence_label !== "low"

type Scan = Pick<MixResponse, "sections" | "heard" | "done" | "query_duration">

/** Null if there is nothing to measure. */
export function coverageOf(scan: Scan | undefined): Coverage | null {
  if (!scan?.sections.length) return null
  const { sections, done } = scan
  const end = done ? scan.query_duration : Math.min(scan.heard, scan.query_duration)
  if (!(end > 0)) return null

  const places = new Map<string, MixSection[]>()
  for (const s of sections) places.set(s.track_id, [...(places.get(s.track_id) ?? []), s])
  const sure = sections.filter(isSure)
  const songs = [...places.values()].map((all) => {
    const certain = all.filter(isSure)
    const counted = certain.length > 0
    const seconds = covered(counted ? certain : all, end)
    return { section: all[0], percent: inPercent(seconds, end), counted, returns: all.length > 1, seconds }
  })
  const seconds = covered(sure, end)
  const identified = sure.length ? inPercent(seconds, end) : 0
  const added = songs.reduce((sum, song) => sum + (song.counted ? song.seconds : 0), 0)
  return {
    songs,
    identified,
    unidentified: 100 - identified,
    overlaps: added - seconds >= 1,
    whole: done,
  }
}

export const percentText = (percent: number) => (percent ? `${percent}%` : "under 1%")

/** What the shares are a part of. */
export const ofWhat = ({ whole }: Coverage) => (whole ? "of the clip" : "of the part checked")

/** One song's share in words, or nothing if it isn't among them. */
export function shareText(coverage: Coverage | null, trackId: string): string {
  const song = coverage?.songs.find((s) => s.section.track_id === trackId)
  if (!coverage || !song) return ""
  return `${percentText(song.percent)} ${ofWhat(coverage)}${song.returns ? " in all" : ""}`
}

/** The total in a sentence. */
export const totalText = (coverage: Coverage) =>
  `Identified: ${coverage.identified}% ${ofWhat(coverage)}. Unidentified: ${coverage.unidentified}%.`

/** What a reader has to know to read the figures right. */
export function coverageNotes({ songs, overlaps, unidentified }: Coverage): string[] {
  return [
    overlaps && "Songs that play at the same time each count in full.",
    songs.some((s) => !s.counted) && "Low confidence means it may be chance, so it doesn't count as identified.",
    unidentified > 0 && "Unidentified means that no song in the catalogue matched.",
  ].filter((note) => !!note) as string[]
}
