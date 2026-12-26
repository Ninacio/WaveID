/** Decode a clip and the matching stretch of a track so they can play in step. */

import { getTrackAudioUrl } from "@/lib/api"
import { audioContext } from "@/lib/audio"
import { cutMp3, cutWav } from "@/lib/cut"
import { LineUp, noteStarts } from "@/lib/line-up"
import { evenOut, loudness, mono } from "@/lib/loudness"

export interface Lane {
  buffer: AudioBuffer
  peaks: number[]
}

export type PlayTarget = "both" | "clip" | "reference"

const BARS = 120
/** The most the clip and the track may be out of step, in seconds. */
const ASTRAY = 2.5
/** Seconds in each piece compared to put them in step. */
const PIECE = 1.5
/** Seconds from one such piece to the next. */
const EVERY = 6
/** The least the two must agree to be taken as the same recording. */
const SAME = 0.45

function peaksOf(buffer: AudioBuffer): number[] {
  const data = buffer.getChannelData(0)
  const step = data.length / BARS
  const peaks = Array.from({ length: BARS }, (_, bar) => {
    let peak = 0
    const end = Math.min(Math.floor((bar + 1) * step), data.length)
    for (let i = Math.floor(bar * step); i < end; i++) {
      peak = Math.max(peak, Math.abs(data[i]))
    }
    return peak
  })
  const loudest = Math.max(...peaks) || 1
  return peaks.map((peak) => peak / loudest)
}

/** Copy `duration` seconds from `start`; anything outside the source is silence. */
function slice(source: AudioBuffer, start: number, duration: number): AudioBuffer {
  const rate = source.sampleRate
  const out = audioContext().createBuffer(
    source.numberOfChannels,
    Math.max(1, Math.round(duration * rate)),
    rate
  )
  const from = Math.round(start * rate)
  for (let channel = 0; channel < source.numberOfChannels; channel++) {
    const data = source.getChannelData(channel).subarray(Math.max(from, 0))
    const at = Math.max(-from, 0)
    if (at < out.length) {
      out.getChannelData(channel).set(data.subarray(0, out.length - at), at)
    }
  }
  return out
}

async function decode(bytes: ArrayBuffer) {
  return audioContext().decodeAudioData(bytes)
}

/** Part of the clip; `seconds` past its end are left out. */
async function loadClip(file: File, from: number, seconds: number): Promise<AudioBuffer> {
  const cut = /\.wav$/i.test(file.name)
    ? await cutWav(file, () => from, seconds)
    : await cutMp3(file, from, seconds)
  const sound = await decode(cut?.bytes ?? (await file.arrayBuffer()))
  const skip = cut?.skip ?? from
  return slice(sound, skip, Math.min(seconds, sound.duration - skip))
}

/** Only the stretch is downloaded: a whole hour-long track would not fit in the browser's
 * memory. */
async function loadStretch(trackId: string, start: number, duration: number, signal: AbortSignal) {
  // The clip can begin before the track does; that part is silence.
  const from = Math.max(start, 0)
  const url = getTrackAudioUrl(trackId, from, Math.max(start + duration - from, 0.1))
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error("Could not load the reference audio.")
  return slice(await decode(await response.arrayBuffer()), start - from, duration)
}

const middle = (values: number[]) => [...values].sort((a, b) => a - b)[values.length >> 1]

/** Follows the clip through the track by its sound, given roughly where and how fast it
 * runs. `track` begins `ASTRAY` seconds early. Gives how many seconds later in the track the
 * clip really begins, and its speed. */
function follow(clip: AudioBuffer, track: AudioBuffer, rate: number) {
  const unknown = { late: 0, rate }
  const last = clip.duration - PIECE
  if (last < 0) return unknown
  const sound = clip.getChannelData(0)
  const whole = track.getChannelData(0)
  const piece = (at: number) => {
    const from = Math.round(at * clip.sampleRate)
    const samples = sound.subarray(from, from + Math.round(PIECE * clip.sampleRate))
    return noteStarts(samples, clip.sampleRate)
  }

  // First the middle, at a few speeds: the one given can be a little out.
  const centre = last / 2
  const near = [-3, -1.5, 0, 1.5, 3]
    .map((away) => Math.min(last, Math.max(0, centre + away)))
    .map((at) => ({ at, starts: piece(at) }))
  const from = Math.max(0, ASTRAY + centre * rate - 6)
  const part = whole.subarray(
    Math.round(from * track.sampleRate),
    Math.round((from + 16) * track.sampleRate)
  )
  let best = { agreement: 0, late: 0, speed: rate }
  for (let change = -0.02; change < 0.021; change += 0.0025) {
    const speed = rate * (1 + change)
    const line = new LineUp(noteStarts(part, track.sampleRate, speed), ASTRAY / 2)
    for (const { at, starts } of near) {
      line.add(starts, (ASTRAY + centre * rate - from) / speed + at - centre)
    }
    const { late, agreement } = line.best
    if (agreement > best.agreement) best = { agreement, late, speed }
  }
  if (best.agreement < SAME) return unknown
  const { speed } = best
  /** The track's time where the clip begins, as `track` counts it. */
  const zero = ASTRAY + centre * rate + best.late * speed - centre * speed

  // Then outwards a few seconds at a time, so that what is left of the error stays small.
  const song = noteStarts(whole, track.sampleRate, speed)
  const found = [{ at: centre, late: 0 }]
  for (const step of [EVERY, -EVERY]) {
    let late = 0
    for (let at = centre + step; at >= 0 && at <= last; at += step) {
      const line = new LineUp(song, 0.2)
      line.add(piece(at), zero / speed + at + late)
      if (line.late === null) continue
      late += line.late
      found.push({ at, late })
    }
  }
  const slopes = found.flatMap((a, i) =>
    found
      .slice(i + 1)
      .filter((b) => Math.abs(b.at - a.at) >= 2 * EVERY)
      .map((b) => (b.late - a.late) / (b.at - a.at))
  )
  const slope = slopes.length >= 6 ? middle(slopes) : 0
  const drift = Math.abs(slope) < 0.01 ? slope : 0
  const late = middle(found.map((f) => f.late - drift * f.at))
  return { late: zero + late * speed - ASTRAY, rate: speed * (1 + drift) }
}

/** The part of a clip to compare, and where it lies in a track, in seconds. */
export interface Part {
  track_id: string
  from: number
  seconds: number
  /** The track's time at `from`. */
  start: number
  /** Track seconds per clip second, so an altered clip and the track stay in step. */
  rate: number
}

export interface Matched {
  lane: Lane
  /** The place and speed as they turned out by ear. */
  start: number
  rate: number
  /** What to multiply the track by so that it sounds as loud as the clip. */
  level: number
}

/** Loads the clip's part, then the track's, put in step with it. */
export async function loadLanes(
  file: File,
  { track_id, from, seconds, start, rate }: Part,
  signal: AbortSignal,
  onClip: (lane: Lane) => void
): Promise<Matched> {
  const clip = await loadClip(file, from, seconds)
  signal.throwIfAborted()
  onClip({ buffer: clip, peaks: peaksOf(clip) })
  const wide = await loadStretch(
    track_id,
    start - ASTRAY,
    clip.duration * rate + 2 * ASTRAY,
    signal
  )
  const exact = follow(clip, wide, rate)
  const track = slice(wide, ASTRAY + exact.late, clip.duration * exact.rate)
  return {
    lane: { buffer: track, peaks: peaksOf(track) },
    start: start + exact.late,
    rate: exact.rate,
    level: evenOut(loudness(mono(track), track.sampleRate), loudness(mono(clip), clip.sampleRate)),
  }
}
