/** What it takes to go from a clip to the original of a song in it, and back, without
 * anyone hearing a seam: the same tempo, the same key and the right moment. */

import { breather } from "@/lib/breather"
import { fourier } from "@/lib/fft"
import { LineUp, noteStarts, STEP } from "@/lib/line-up"
import { mono } from "@/lib/loudness"

const SIZE = 16384
/** Places at which the keys are compared. */
const PLACES = 8
/** The lowest note compared, how many steps upwards, and steps in an octave. */
const LOWEST = 110
const NOTES = 540
const OCTAVE = 120
/** A song further from its own key than this many semitones keeps to its own: that it was
 * changed is what there is to hear. */
const FAR = 2.5
/** Seconds either side of a moment in which the two recordings should agree. */
const AROUND = 0.75
/** Places tried when looking for a sound in its own recording, and how alike it must be. */
const CANDIDATES = 10
const SAME_SOUND = 0.6

/** How strong each note is, with the overall colour of the sound taken out. `pitch` reads
 * the recording as if it were played that much higher. */
function notes(power: Float32Array, rate: number, pitch: number): Float32Array {
  const levels = Float32Array.from({ length: NOTES }, (_, n) => {
    const bin = ((LOWEST * 2 ** (n / OCTAVE)) / pitch / rate) * SIZE
    const low = Math.floor(bin)
    return Math.log(power[low] * (low + 1 - bin) + power[low + 1] * (bin - low) + 1e-9)
  })
  const near = 15
  return levels.map((level, n) => {
    const part = levels.subarray(Math.max(0, n - near), n + near + 1)
    return level - part.reduce((sum, one) => sum + one, 0) / part.length
  })
}

async function power(
  sound: AudioBuffer,
  starts: number[],
  rest: () => Promise<void>
): Promise<Float32Array> {
  const out = new Float32Array(SIZE / 2 + 1)
  for (const start of starts) {
    const re = new Float32Array(SIZE)
    re.set(mono(sound, start, SIZE / sound.sampleRate).subarray(0, SIZE))
    for (let i = 0; i < SIZE; i++) re[i] *= 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE)
    const im = new Float32Array(SIZE)
    fourier(re, im)
    for (let i = 0; i < out.length; i++) out[i] += re[i] ** 2 + im[i] ** 2
    await rest()
  }
  return out
}

/** How many times as high as the track the clip sounds. A record that turns faster also
 * sounds higher, but most software keeps the key, and over a few percent the server can't
 * tell. `track` begins where the clip does. */
export async function pitchOf(
  clip: AudioBuffer,
  track: AudioBuffer,
  rate: number,
  semitones: number
) {
  const choices = [1, rate, 2 ** (semitones / 12)]
  if (choices.every((choice) => Math.abs(choice - 1) < 0.003)) return 1
  const last = clip.duration - SIZE / clip.sampleRate
  if (last <= 0) return 1
  const rest = breather()
  const places = Array.from({ length: PLACES }, (_, i) => (last * i) / (PLACES - 1))
  const heard = notes(await power(clip, places, rest), clip.sampleRate, 1)
  const song = await power(
    track,
    places.map((at) => at * rate),
    rest
  )
  let best = 1
  let most = -Infinity
  for (const choice of choices) {
    const other = notes(song, track.sampleRate, choice)
    let both = 0
    let own = 1e-9
    for (let n = 0; n < NOTES; n++) {
      both += heard[n] * other[n]
      own += other[n] ** 2
    }
    const fit = both / Math.sqrt(own)
    if (fit > most) {
      most = fit
      best = choice
    }
  }
  return Math.abs(12 * Math.log2(best)) > FAR ? 1 : best
}

/** The best moment between two others to go from one recording to the other: where they
 * agree, and where a note begins, which covers the change. Both are note starts, in step
 * with each other. All in seconds. */
export function handover(a: Float32Array, b: Float32Array, from: number, to: number): number {
  const first = Math.max(0, Math.round(from / STEP))
  const last = Math.min(a.length, b.length, Math.round(to / STEP)) - 1
  if (last <= first) return from
  const around = Math.round(AROUND / STEP)
  const agree = (at: number) => {
    let both = 0
    let ownA = 1e-9
    let ownB = 1e-9
    const end = Math.min(a.length, b.length, at + around)
    for (let i = Math.max(0, at - around); i < end; i++) {
      both += a[i] * b[i]
      ownA += a[i] ** 2
      ownB += b[i] ** 2
    }
    return both / Math.sqrt(ownA * ownB)
  }
  const start = (at: number) => {
    let sum = 0
    for (let i = at; i < Math.min(at + 6, a.length, b.length); i++) sum += a[i] + b[i]
    return sum
  }
  let loudest = 1e-9
  for (let at = first; at <= last; at++) loudest = Math.max(loudest, start(at))
  const step = Math.round(0.1 / STEP)
  let best = first
  let most = -Infinity
  for (let part = first; part <= last; part += step) {
    const fit = agree(part)
    for (let at = part; at < Math.min(part + step, last + 1); at++) {
      const value = fit + (0.6 * start(at)) / loudest
      if (value > most) {
        most = value
        best = at
      }
    }
  }
  return best * STEP
}

/** Where in `sound` the last thing heard begins, in seconds, given roughly where. Exact to
 * the sample if it is the same recording; null if it isn't in there. */
export function placeOf(
  heard: Float32Array,
  sound: AudioBuffer,
  guess: number,
  reach: number
): number | null {
  const rate = sound.sampleRate
  // Only what is within reach.
  const first = Math.max(0, guess - reach - 0.1)
  const whole = mono(sound, first, guess + reach + 0.1 + heard.length / rate - first)
  const line = new LineUp(noteStarts(whole, rate), reach)
  line.add(noteStarts(heard, rate), guess - first)
  // The change between samples: bass is much the same from one bar to the next.
  for (const sound of [heard, whole]) {
    for (let i = sound.length - 1; i > 0; i--) sound[i] -= sound[i - 1]
  }
  const alike = (at: number, skip: number) => {
    let both = 0
    let own = 1e-9
    let other = 1e-9
    for (let i = 0; i < heard.length; i += skip) {
      const b = whole[at + i] ?? 0
      both += heard[i] * b
      own += heard[i] ** 2
      other += b * b
    }
    return both / Math.sqrt(own * other)
  }
  // Drums that repeat start alike in many places, but only one has the very same sound.
  let best = 0
  let most = 0
  for (const late of line.likely(CANDIDATES)) {
    const middle = Math.round((guess - first + late) * rate)
    const far = Math.round(0.004 * rate)
    for (let at = middle - far; at <= middle + far; at++) {
      const fit = alike(at, 31)
      if (fit > most) {
        most = fit
        best = at
      }
    }
  }
  if (most < SAME_SOUND) return null
  const near = best
  most = 0
  for (let at = near - 3; at <= near + 3; at++) {
    const fit = alike(at, 1)
    if (fit > most) {
      most = fit
      best = at
    }
  }
  return first + best / rate
}
