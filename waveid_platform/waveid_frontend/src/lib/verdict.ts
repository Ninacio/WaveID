import type { QueryMatch, QueryResponse, TrackPosition } from "@/lib/api"

export interface Reason {
  title: string
  detail: string
}

const HEADLINE: Record<QueryResponse["confidence_label"], string> = {
  high: "Likely the same song",
  medium: "Possibly the same song",
  low: "No clear match",
}

export function headline(label: QueryResponse["confidence_label"]): string {
  return HEADLINE[label] ?? HEADLINE.low
}

const points = (value: number) => {
  const text = (Math.abs(value) * 100).toFixed(1)
  return `${text} point${text === "1.0" ? "" : "s"}`
}

function leadReason(lead: number | null): Reason {
  if (lead === null) {
    return {
      title: "Nothing to compare it with",
      detail: "It is the only track in your catalogue.",
    }
  }
  if (lead < 0) {
    return {
      title: "Another track sounds closer",
      detail: `It is ahead by ${points(lead)}, but fits the clip less well overall.`,
    }
  }
  if (lead < 0.02) {
    return {
      title: "Another track is nearly as close",
      detail: `Only ${points(lead)} between them.`,
    }
  }
  return {
    title: "Nothing else is close",
    detail: `The next track trails by ${points(lead)}.`,
  }
}

function changeReason({ rate, semitones }: TrackPosition): Reason {
  const changes: string[] = []
  const percent = Math.round(Math.abs(rate - 1) * 100)
  if (percent >= 2) changes.push(`${percent}% ${rate > 1 ? "faster" : "slower"}`)
  if (semitones !== 0) {
    const steps = Math.abs(semitones)
    changes.push(
      `${steps} semitone${steps === 1 ? "" : "s"} ${semitones > 0 ? "higher" : "lower"}`
    )
  }
  if (changes.length === 0) {
    return { title: "Same speed and pitch", detail: "It plays just as it does in the track." }
  }
  return {
    title: "It has been altered",
    detail: `Your clip is ${changes.join(" and ")} than the track.`,
  }
}

const asPercent = (fit: number) => `${Math.round(Math.max(0, fit) * 100)}%`

/** Why the top match got its label, in plain words. */
export function reasons(result: QueryResponse, top: QueryMatch): Reason[] {
  const total =
    top.coverage > 0
      ? Math.round(top.hits / top.coverage)
      : Math.max(1, Math.round(result.query_duration - 1))
  const high = result.confidence_label === "high"
  const moments = `${top.hits} of ${total} moment${total === 1 ? "" : "s"} line${total === 1 || top.hits === 1 ? "s" : ""} up`

  if (top.position && top.fit !== null) {
    return [
      {
        title: `The audio is a ${asPercent(top.fit)} fit`,
        detail:
          top.fit >= 0.45
            ? "Other songs rarely get past 30%."
            : "Low, but no other track compared comes close.",
      },
      {
        title: moments,
        detail:
          top.hits === total
            ? "The whole clip follows the track."
            : "The rest may be covered by other sound.",
      },
      changeReason(top.position),
    ]
  }

  const noFit: Reason[] =
    top.fit === null
      ? []
      : [
          {
            title: "The audio doesn't fit",
            detail: `Laid over the track, the best spot is a ${asPercent(top.fit)} fit. A real match is usually above 55%.`,
          },
        ]
  return [
    ...noFit,
    {
      title: moments,
      detail:
        high || top.coverage >= 0.7
          ? "They fall in the same order as in the song."
          : top.hits <= 1
            ? "That can happen by chance."
            : "A clear match usually has more.",
    },
    {
      title: `They sound ${(top.similarity * 100).toFixed(1)}% alike`,
      detail: high
        ? "Measured along the stretch that matches."
        : "Different songs can score this high too.",
    },
    leadReason(result.similarity_gap),
  ].slice(0, 3)
}

export function formatTime(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds))
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`
}

/** Every time the clip's audio starts in the track, in order. */
export function startTimes(match: QueryMatch): string[] {
  if (!match.position) return []
  const { start, repeats } = match.position
  return [start, ...repeats].sort((a, b) => a - b).map(formatTime)
}

/** Where the clip starts in the track. Without an exact position, a rough guess:
 * the offset most lined-up moments agree on. */
export function trackOffset(match: QueryMatch): number | null {
  if (match.position) return match.position.start
  const offsets = match.segments.map((s) => s.ref_start - s.query_start)
  let best: number | null = null
  let votes = 0
  for (const offset of offsets) {
    const count = offsets.filter((other) => Math.abs(other - offset) < 0.5).length
    if (count > votes) {
      votes = count
      best = offset
    }
  }
  return best
}
