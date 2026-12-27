/** Decode a clip and the matching stretch of a track so they can play in step. */

import { getTrackAudioUrl } from "@/lib/api"
import { audioContext } from "@/lib/audio"
import { bothEars } from "@/lib/both-ears"
import { pageTurn } from "@/lib/breather"
import { cutMp3, cutWav } from "@/lib/cut"
import { cutM4a } from "@/lib/cut-m4a"
import { LineUp, noteStarts } from "@/lib/line-up"
import { evenOut, loudness, mono } from "@/lib/loudness"
import { followTune } from "@/lib/tune"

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
/** Seconds of the clip whose notes are compared, and how far they can be out after that. */
const TUNE = 16
const TUNED = 0.04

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
  return bothEars(await audioContext().decodeAudioData(bytes))
}

/** Part of the clip; `seconds` past its end are left out. */
export async function loadClip(file: File, from: number, seconds: number): Promise<AudioBuffer> {
  const cut = /\.wav$/i.test(file.name)
    ? await cutWav(file, () => from, seconds)
    : /\.m4a$/i.test(file.name)
      ? await cutM4a(file, () => from, seconds)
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
 * runs. Which notes sound when says where they are the same; note starts alone can be a
 * beat out, but are more exact. `track` begins `ASTRAY` seconds early. Gives how many seconds later in the track the
 * clip really begins, and its speed. */
async function follow(clip: AudioBuffer, track: AudioBuffer, rate: number, pitches: number[]) {
  const unknown = { late: 0, rate, sure: false }
  const last = clip.duration - PIECE
  if (last < 0) return unknown
  const sound = clip.getChannelData(0)
  const whole = track.getChannelData(0)
  const piece = (at: number) => {
    const from = Math.round(at * clip.sampleRate)
    const samples = sound.subarray(from, from + Math.round(PIECE * clip.sampleRate))
    return noteStarts(samples, clip.sampleRate)
  }

  const centre = last / 2
  const seconds = Math.min(TUNE, clip.duration)
  const half = clip.duration / 2
  const early = (half - seconds / 2) * rate
  const tuned = await followTune(
    slice(clip, half - seconds / 2, seconds),
    slice(track, early, seconds * rate + 2 * ASTRAY),
    rate,
    ASTRAY + half * rate - early,
    ASTRAY / 2,
    pitches
  )
  const pace = tuned?.rate ?? rate
  /** The track's time at `centre`, as `track` counts it. */
  const there = tuned
    ? ASTRAY + half * rate + tuned.late - (half - centre) * pace
    : ASTRAY + centre * rate

  // First the middle, at a few speeds: the one given can be a little out.
  const near = [-3, -1.5, 0, 1.5, 3]
    .map((away) => Math.min(last, Math.max(0, centre + away)))
    .map((at) => ({ at, starts: piece(at) }))
  const from = Math.max(0, there - 6)
  const part = whole.subarray(
    Math.round(from * track.sampleRate),
    Math.round((from + 16) * track.sampleRate)
  )
  let best = { agreement: 0, late: 0, speed: pace }
  const steps = tuned ? 1 : 8
  const reach = tuned ? TUNED : ASTRAY / 2
  for (let i = -steps; i <= steps; i++) {
    const speed = pace * (1 + (i * 0.02) / 8 / (tuned ? 4 : 1))
    const line = new LineUp(noteStarts(part, track.sampleRate, speed), reach)
    for (const { at, starts } of near) {
      line.add(starts, (there - from) / speed + at - centre)
    }
    const { late, agreement } = line.best
    if (agreement > best.agreement) best = { agreement, late, speed }
  }
  await pageTurn()
  if (best.agreement < SAME) {
    if (!tuned) return unknown
    return { late: there - centre * pace - ASTRAY, rate: pace, sure: false }
  }
  const { speed } = best
  /** The track's time where the clip begins, as `track` counts it. */
  const zero = there + (best.late - centre) * speed

  // Then outwards a few seconds at a time, so that what is left of the error stays small.
  const song = noteStarts(whole, track.sampleRate, speed)
  const found = [{ at: centre, late: 0 }]
  for (const step of [EVERY, -EVERY]) {
    let late = 0
    for (let at = centre + step; at >= 0 && at <= last; at += step) {
      const line = new LineUp(song, tuned ? TUNED : 0.2)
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
  return { late: zero + late * speed - ASTRAY, rate: speed * (1 + drift), sure: true }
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
  /** How much higher the clip sounds. */
  semitones?: number
}

export interface Matched {
  lane: Lane
  /** The track's part and `more` seconds of the clip's time after it, or up to where the
   * track falls silent. */
  onward: AudioBuffer
  /** The place and speed as they turned out by ear. */
  start: number
  rate: number
  /** Whether they could be put in step by ear. */
  sure: boolean
  /** What to multiply the track by so that it sounds as loud as the clip. */
  level: number
}

/** Seconds until there is nothing more to hear. */
function heardUntil(sound: AudioBuffer): number {
  let last = 0
  for (let channel = 0; channel < sound.numberOfChannels; channel++) {
    const data = sound.getChannelData(channel)
    let at = data.length
    while (at > last && Math.abs(data[at - 1]) < 0.001) at--
    last = Math.max(last, at)
  }
  return last / sound.sampleRate
}

/** Loads the clip's part, then the track's, put in step with it. */
export async function loadLanes(
  file: File,
  { track_id, from, seconds, start, rate, semitones = 0 }: Part,
  signal: AbortSignal,
  onClip: (lane: Lane) => void,
  more = 0
): Promise<Matched> {
  const clip = await loadClip(file, from, seconds)
  signal.throwIfAborted()
  onClip({ buffer: clip, peaks: peaksOf(clip) })
  const width = clip.duration * rate + 2 * ASTRAY
  const all = await loadStretch(track_id, start - ASTRAY, width + more * rate, signal)
  const wide = more ? slice(all, 0, width) : all
  const exact = await follow(clip, wide, rate, [1, rate, 2 ** (semitones / 12)])
  await pageTurn()
  const track = slice(wide, ASTRAY + exact.late, clip.duration * exact.rate)
  const peaks = peaksOf(track)
  const own = loudness(mono(track), track.sampleRate)
  await pageTurn()
  const level = evenOut(own, loudness(mono(clip), clip.sampleRate))
  await pageTurn()
  signal.throwIfAborted()
  let onward = track
  if (more) {
    const longer = slice(all, ASTRAY + exact.late, (clip.duration + more) * exact.rate)
    const seconds = heardUntil(longer)
    if (seconds > track.duration) onward = slice(longer, 0, seconds)
  }
  return {
    lane: { buffer: track, peaks },
    onward,
    start: start + exact.late,
    rate: exact.rate,
    sure: exact.sure,
    level,
  }
}
