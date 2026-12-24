import type { QueryMatch, QueryResponse } from "@/lib/api"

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

/** Why the top match got its label, in plain words. */
export function reasons(result: QueryResponse, top: QueryMatch): Reason[] {
  const total =
    top.coverage > 0
      ? Math.round(top.hits / top.coverage)
      : Math.max(1, Math.round(result.query_duration - 1))
  const high = result.confidence_label === "high"
  return [
    {
      title: `${top.hits} of ${total} moment${total === 1 ? "" : "s"} line${total === 1 || top.hits === 1 ? "s" : ""} up`,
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
  ]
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
