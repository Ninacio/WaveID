import type { MixResponse, MixSection } from "@/lib/api"
import { coverageOf, percentText, shareText, totalText } from "@/lib/coverage"
import type { NameSong } from "@/lib/songs"
import { formatTime } from "@/lib/verdict"

/** Shorter stretches without a song are only the join between two. */
const GAP = 15

/** A name for each place, which it keeps when the scan moves its ends: the song, and which of
 * its places it is. */
export function sectionKeys(sections: MixSection[]): Map<MixSection, string> {
  const seen = new Map<string, number>()
  return new Map(
    sections.map((section) => {
      const nth = (seen.get(section.track_id) ?? 0) + 1
      seen.set(section.track_id, nth)
      return [section, `${section.track_id}-${nth}`]
    })
  )
}

/** Songs that cross for less than these seconds are drawn after one another. */
const CROSSING = 2

/** Songs playing under another one go on a line of their own. */
export function inRows(sections: MixSection[]): MixSection[][] {
  const rows: MixSection[][] = []
  for (const section of sections) {
    const row = rows.find((r) => section.query_start >= r[r.length - 1].query_end - CROSSING)
    if (row) row.push(section)
    else rows.push([section])
  }
  return rows
}

export const isPlayingAt = (section: MixSection, time: number) =>
  time >= section.query_start && time < section.query_end

export interface Stretch {
  start: number
  end: number
}

/** The parts of a clip in which no song was found, as far as it has been listened to. */
export function gaps(sections: MixSection[], heard: number): Stretch[] {
  const found: Stretch[] = []
  let at = 0
  for (const { query_start, query_end } of [
    ...sections,
    { query_start: heard, query_end: heard },
  ]) {
    if (query_start - at >= GAP) found.push({ start: at, end: query_start })
    at = Math.max(at, query_end)
  }
  return found
}

interface Entry extends Stretch {
  /** Null where no song was found. */
  song: (ReturnType<NameSong> & { section: MixSection }) | null
}

function entries(mix: MixResponse, nameSong: NameSong): Entry[] {
  const songs = mix.sections.map((section) => ({
    start: section.query_start,
    end: section.query_end,
    song: { ...nameSong(section.track_id, section.filename), section },
  }))
  const unknown = gaps(mix.sections, mix.heard).map((gap) => ({ ...gap, song: null }))
  return [...songs, ...unknown].sort((a, b) => a.start - b.start)
}

const stem = (filename: string) => filename.replace(/\.[^.]+$/, "")

const HOW_SURE = { high: "", medium: " (likely)", low: " (not sure)" }

function asText(filename: string, mix: MixResponse, nameSong: NameSong) {
  const lines = entries(mix, nameSong).map(({ start, song }) => {
    if (!song) return `${formatTime(start)} Unknown`
    const name = [song.artist, song.name].filter(Boolean).join(" - ")
    return `${formatTime(start)} ${name}${HOW_SURE[song.section.confidence_label]}`
  })
  if (!mix.done) lines.push("", `Only the first ${formatTime(mix.heard)} was checked.`)
  const coverage = coverageOf(mix)
  if (coverage) {
    lines.push("", "Share of the clip:")
    for (const { section, percent, counted } of coverage.songs) {
      const { name } = nameSong(section.track_id, section.filename)
      lines.push(`${name} ${percentText(percent)}${counted ? "" : HOW_SURE.low}`)
    }
    lines.push("", totalText(coverage))
  }
  return [stem(filename), "", ...lines, ""].join("\n")
}

/** With the hours, or a spreadsheet would take minutes for hours. */
function clock(seconds: number) {
  const whole = Math.max(0, Math.round(seconds))
  const part = (value: number) => String(value % 60).padStart(2, "0")
  return `${Math.floor(whole / 3600)}:${part(Math.floor(whole / 60))}:${part(whole)}`
}

function cell(value: string) {
  // A spreadsheet would run a name that begins like a formula.
  const safe = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value
  return /[",\r\n]/.test(safe) ? `"${safe.replaceAll('"', '""')}"` : safe
}

export const sheet = (rows: string[][]) =>
  rows.map((row) => row.map(cell).join(",") + "\r\n").join("")

function asCsv(_: string, mix: MixResponse, nameSong: NameSong) {
  const coverage = coverageOf(mix)
  const shares = new Map(coverage?.songs.map((s) => [s.section.track_id, percentText(s.percent)]))
  const rows = entries(mix, nameSong).map(({ start, end, song }) => [
    clock(start),
    clock(end),
    song?.name ?? "Unknown",
    song?.artist ?? "",
    song?.isrc ?? "",
    song ? clock(song.section.ref_start) : "",
    song?.section.confidence_label ?? "",
    song ? (shares.get(song.section.track_id) ?? "") : "",
  ])
  const head = ["Start", "End", "Title", "Artist", "ISRC", "From in the track", "Confidence"]
  // Without a title, so that these aren't taken for songs.
  const total = (label: string, percent: number) => [label, "", "", "", "", "", "", `${percent}%`]
  const totals = coverage
    ? [total("Identified", coverage.identified), total("Unidentified", coverage.unidentified)]
    : []
  return sheet([[...head, "Song's share of the clip"], ...rows, ...totals])
}

const FRAMES = 75

function asCue(filename: string, mix: MixResponse, nameSong: NameSong) {
  const quoted = (text: string) => `"${text.replaceAll('"', "'").replace(/\s+/g, " ")}"`
  const lines = [
    `TITLE ${quoted(stem(filename))}`,
    `FILE ${quoted(filename)} ${/\.mp3$/i.test(filename) ? "MP3" : "WAVE"}`,
  ]
  const coverage = coverageOf(mix)
  if (coverage) lines.unshift(`REM COMMENT ${quoted(totalText(coverage))}`)
  let last = -1
  let number = 0
  for (const { start, song } of entries(mix, nameSong)) {
    // The first track of a cue sheet begins with the file, and no two begin together.
    const at = number ? Math.round(start * FRAMES) : 0
    if (at <= last || number === 99) continue
    last = at
    number += 1
    const two = (value: number) => String(value).padStart(2, "0")
    const seconds = Math.floor(at / FRAMES)
    lines.push(`  TRACK ${two(number)} AUDIO`, `    TITLE ${quoted(song?.name ?? "Unknown")}`)
    if (song?.artist) lines.push(`    PERFORMER ${quoted(song.artist)}`)
    const share = song && shareText(coverage, song.section.track_id)
    if (share) lines.push(`    REM COMMENT ${quoted(share)}`)
    if (/^[A-Z0-9]{12}$/i.test(song?.isrc ?? "")) lines.push(`    ISRC ${song?.isrc}`)
    lines.push(
      `    INDEX 01 ${two(Math.floor(seconds / 60))}:${two(seconds % 60)}:${two(at % FRAMES)}`
    )
  }
  return lines.join("\r\n") + "\r\n"
}

export const FORMATS = {
  text: {
    label: "Text",
    about: "Start times and names, to paste under a video or a mix, and each song's share.",
    write: asText,
    file: (filename: string) => `${stem(filename)} tracklist.txt`,
    type: "text/plain",
  },
  csv: {
    label: "Spreadsheet",
    about: "A CSV file with a row for each song, its times, ISRC, confidence and share of the clip.",
    write: asCsv,
    file: (filename: string) => `${stem(filename)} tracklist.csv`,
    type: "text/csv",
  },
  cue: {
    label: "Cue sheet",
    about: "Keep it beside the audio file, and players that read cue sheets show each song.",
    write: asCue,
    file: (filename: string) => `${stem(filename)}.cue`,
    type: "application/x-cue",
  },
}

export type Format = keyof typeof FORMATS

export function saveTracklist(format: Format, filename: string, contents: string) {
  const { file, type } = FORMATS[format]
  saveText(file(filename), contents, type)
}

export function saveText(name: string, contents: string, type: string) {
  // The mark at the front tells spreadsheets and players that accents are UTF-8.
  const blob = new Blob(["\ufeff", contents], { type: `${type};charset=utf-8` })
  const link = document.createElement("a")
  link.href = URL.createObjectURL(blob)
  link.download = name
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
