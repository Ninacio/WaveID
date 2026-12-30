import type { MixResponse, QueryResponse } from "@/lib/api"
import { coverageOf, shareText, totalText } from "@/lib/coverage"
import { count, formatDuration } from "@/lib/format"
import { mixWords, pairsIn } from "@/lib/pairs"
import type { NameSong } from "@/lib/songs"
import { headline, startTimes } from "@/lib/verdict"

const alteration = (rate: number, semitones: number) => {
  const percent = Math.round(Math.abs(rate - 1) * 100)
  return [
    percent > 0 && `${percent}% ${rate > 1 ? "faster" : "slower"}`,
    semitones !== 0 &&
      `${count(Math.abs(semitones), "semitone")} ${semitones > 0 ? "higher" : "lower"}`,
  ].filter((part) => !!part)
}

type Heard = { track_id: string; filename: string }

/** The verdict on the clip as a whole. */
function verdict(result: QueryResponse, called: (song: Heard) => string): string {
  const [top] = result.matches
  if (!top) return "No match found."
  const { confidence_label: label } = result
  if (label === "low") return `No clear match. The closest track is ${called(top)}.`
  const starts = new Intl.ListFormat("en").format(startTimes(top))
  const details = [
    called(top),
    starts && `from ${starts} in the track`,
    ...(top.position ? alteration(top.position.rate, top.position.semitones) : []),
    `${label} confidence`,
  ]
  return `${headline(label)}: ${details.filter(Boolean).join(", ")}`
}

/** A check's result in plain words, to paste somewhere else. `several` is whether the
 * songs in the clip are the answer, or may be once the scan is done, rather than one
 * verdict on all of it. */
export function resultText(
  filename: string,
  result: QueryResponse,
  scan: MixResponse | undefined,
  several: boolean,
  nameSong: NameSong
): string {
  const called = ({ track_id, filename }: Heard) => {
    const { name, artist } = nameSong(track_id, filename)
    return artist ? `${name} by ${artist}` : name
  }
  const sections = scan?.sections ?? []
  const songs = new Set(sections.map((s) => s.track_id)).size
  const coverage = coverageOf(scan)
  const lines = [`${filename} (${formatDuration(result.query_duration)})`]
  if (!several) lines.push(verdict(result, called))
  else if (!sections.length) lines.push("No songs found yet. The scan was still running.")
  if (sections.length) {
    lines.push(
      several ? `${count(songs, "song")} found:` : "Songs in this clip:",
      ...sections.map((s) =>
        [
          `${formatDuration(s.query_start)} to ${formatDuration(s.query_end)}: ${called(s)}`,
          `from ${formatDuration(s.ref_start)} in the track`,
          ...alteration(s.rate, s.semitones),
          ...[shareText(coverage, s.track_id)].filter(Boolean),
          `${s.confidence_label} confidence`,
        ].join(", ")
      )
    )
  }
  if (scan) lines.push(...pairsIn(scan).map((pair) => mixWords(pair, called)))
  if (coverage) lines.push(totalText(coverage))
  if (scan && !scan.done && scan.heard > 0) {
    lines.push(`Only the first ${formatDuration(scan.heard)} had been scanned.`)
  }
  return lines.join("\n")
}
