import type { MixResponse, QueryResponse } from "@/lib/api"
import { coverageNotes, coverageOf, shareText, type Coverage } from "@/lib/coverage"
import { count, formatDuration } from "@/lib/format"
import { mixWords, pairsIn } from "@/lib/pairs"
import type { NamedSong, NameSong } from "@/lib/songs"
import { inRows } from "@/lib/tracklist"
import { headline, moments, pitchChange, speedChange, startTimes } from "@/lib/verdict"

export type Level = QueryResponse["confidence_label"]

export interface SlipSong extends NamedSong {
  id: string
  /** When it plays in the clip. */
  times: string
  /** How much of the clip that is, over all its places; empty if it isn't known. */
  share: string
  /** Where that is in the track. */
  from: string
  /** How it was altered; empty if it wasn't. */
  changes: string
  level: Level
}

/** What is printed on a match slip. */
export interface Slip {
  filename: string
  /** Seconds in the clip. */
  duration: number
  /** When it was checked, if that is still known. */
  when: number | undefined
  verdict: string
  /** Null if nothing was found, or if each song has a level of its own. */
  level: Level | null
  /** The one song the clip is, once that is likely. */
  song: (NamedSong & { id: string }) | null
  /** The songs of a clip that holds several. */
  songs: SlipSong[]
  rows: [label: string, value: string][]
  notes: string[]
  /** How loud the clip is along its length, 0 to 1. */
  outline: number[] | null
  /** The parts of the clip taken up by a song, as shares of its length. As on the timeline,
   * songs that play under another one are on lines of their own. */
  marks: { from: number; to: number; id: string }[][]
}

const totals = ({ identified, unidentified, whole }: Coverage): Slip["rows"] => [
  [whole ? "Identified" : "Identified, of the part checked", `${identified}%`],
  ["Unidentified", `${unidentified}%`],
]

export function makeSlip({
  filename,
  when,
  result,
  scan,
  several,
  outline,
  nameSong,
}: {
  filename: string
  when: number | undefined
  result: QueryResponse
  scan: MixResponse | undefined
  /** Whether the songs in the clip are the answer, rather than one verdict on all of it. */
  several: boolean
  outline: number[] | null
  nameSong: NameSong
}): Slip {
  const duration = result.query_duration
  const slip: Slip = {
    filename,
    duration,
    when,
    verdict: "No match found",
    level: null,
    song: null,
    songs: [],
    rows: [],
    notes: [],
    outline,
    marks: [],
  }
  if (scan && !scan.done && scan.heard > 0) {
    slip.notes.push(
      `Only the first ${formatDuration(scan.heard)} of ${formatDuration(duration)} was checked.`
    )
  }

  const coverage = coverageOf(scan)

  if (several && scan) {
    slip.songs = scan.sections.map((s) => ({
      ...nameSong(s.track_id, s.filename),
      id: s.track_id,
      times: `${formatDuration(s.query_start)} to ${formatDuration(s.query_end)}`,
      share: shareText(coverage, s.track_id),
      from: `From ${formatDuration(s.ref_start)} in the track`,
      changes: [speedChange(s.rate), pitchChange(s.semitones)].filter(Boolean).join(", "),
      level: s.confidence_label,
    }))
    slip.marks = inRows(scan.sections).map((row) =>
      row.map((s, i) => ({
        from: s.query_start / duration,
        // Up to the next one, so that a short crossing isn't drawn twice.
        to: Math.min(s.query_end, row[i + 1]?.query_start ?? Infinity) / duration,
        id: s.track_id,
      }))
    )
    slip.verdict = `${count(new Set(slip.songs.map((s) => s.id)).size, "song")} found`
    slip.notes.push(
      ...pairsIn(scan).map((pair) => mixWords(pair, (s) => nameSong(s.track_id, s.filename).name))
    )
    if (coverage) {
      slip.rows.push(...totals(coverage))
      slip.notes.push(...coverageNotes(coverage))
    }
    return slip
  }

  const [top] = result.matches
  if (!top) {
    slip.notes.push("Nothing in the catalogue resembles this clip.")
    return slip
  }
  const { confidence_label: level } = result
  const named = nameSong(top.track_id, top.filename)
  slip.verdict = headline(level)
  slip.level = level
  if (level === "low") {
    slip.rows.push(["Closest track", [named.name, named.artist].filter(Boolean).join(", ")])
    slip.notes.push("There isn't enough here to say it's the same song.")
  } else {
    slip.song = { ...named, id: top.track_id }
    const starts = new Intl.ListFormat("en").format(startTimes(top))
    if (top.position) {
      slip.rows.push(
        ["Starts in the track at", starts],
        ["Speed", speedChange(top.position.rate) ?? "Same"],
        ["Pitch", pitchChange(top.position.semitones) ?? "Same"]
      )
    }
    if (level === "medium") slip.notes.push("Listen to both before you decide.")
  }
  if (top.fit !== null) {
    slip.rows.push(["Audio fit", `${Math.round(Math.max(0, top.fit) * 100)}%`])
  }
  const { hits, total } = moments(result, top)
  slip.rows.push(["Moments that line up", `${hits} of ${total}`])
  // Only where the clip was also gone through part by part, and holds this song alone.
  const only = coverage?.songs.length === 1 && coverage.songs[0].section.track_id === top.track_id
  if (coverage && only && level !== "low") slip.rows.push(...totals(coverage))
  if (named.isrc && level !== "low") slip.rows.push(["ISRC", named.isrc])
  return slip
}

const BARS = 96
/** The longest clip worth decoding for its outline; the scan gives it for longer ones. */
const LONGEST = 300

/** `outline` with as many bars as fit on a slip, the loudest at 1. */
export function toBars(outline: ArrayLike<number>, bars = BARS): number[] {
  const step = outline.length / bars
  const loud = Array.from({ length: bars }, (_, bar) => {
    let peak = 0
    const end = Math.max(Math.floor((bar + 1) * step), Math.floor(bar * step) + 1)
    for (let i = Math.floor(bar * step); i < end && i < outline.length; i++) {
      peak = Math.max(peak, Math.abs(outline[i]))
    }
    return peak
  })
  const most = Math.max(...loud) || 1
  return loud.map((peak) => peak / most)
}

/** Null if the clip is no longer kept, is too long, or can't be read here. */
export async function clipOutline(file: File, duration: number): Promise<number[] | null> {
  if (!file.size || duration > LONGEST) return null
  try {
    const context = new OfflineAudioContext(1, 1, 8000)
    return toBars((await context.decodeAudioData(await file.arrayBuffer())).getChannelData(0))
  } catch {
    return null
  }
}

/** What to call the picture of a slip. */
export const slipName = (filename: string) =>
  `${filename.replace(/\.[^.]+$/, "") || "Clip"} match slip.png`
