import type { MixResponse, QueryResponse } from "@/lib/api"
import { count, formatDuration } from "@/lib/format"
import { mixWords, pairsIn } from "@/lib/pairs"
import type { NamedSong, NameSong } from "@/lib/songs"
import { headline, moments, pitchChange, speedChange, startTimes } from "@/lib/verdict"

export type Level = QueryResponse["confidence_label"]

export interface SlipSong extends NamedSong {
  id: string
  /** When it plays in the clip. */
  times: string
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
  /** The parts of the clip taken up by a song, as shares of its length. */
  marks: { from: number; to: number; id: string }[]
}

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

  if (several && scan) {
    slip.songs = scan.sections.map((s) => ({
      ...nameSong(s.track_id, s.filename),
      id: s.track_id,
      times: `${formatDuration(s.query_start)} to ${formatDuration(s.query_end)}`,
      from: `From ${formatDuration(s.ref_start)} in the track`,
      changes: [speedChange(s.rate), pitchChange(s.semitones)].filter(Boolean).join(", "),
      level: s.confidence_label,
    }))
    slip.marks = scan.sections.map((s) => ({
      from: s.query_start / duration,
      to: s.query_end / duration,
      id: s.track_id,
    }))
    slip.verdict = `${count(new Set(slip.songs.map((s) => s.id)).size, "song")} found`
    slip.notes.push(
      ...pairsIn(scan).map((pair) => mixWords(pair, (s) => nameSong(s.track_id, s.filename).name))
    )
    if (slip.songs.some((s) => s.level === "low")) {
      slip.notes.push("Low confidence means it may be chance.")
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
