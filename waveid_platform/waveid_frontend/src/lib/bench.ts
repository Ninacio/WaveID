/** The matcher on the home page: a small version of WaveID's audio check. It hears only the
 * bent clip's samples. `bench-songs.ts` says what it searches. */

import { bend as change } from "@/lib/bend"
import type { Ground } from "@/lib/chladni"
import { fourier } from "@/lib/fft"

export const RATE = 32000
/** How long a clip lasts, in seconds, once bent. */
export const CLIP_SECONDS = 3
/** One spectrogram column every 50 ms. */
export const HOP_SECONDS = 0.05
/** One spectrogram row per semitone, from this MIDI note up. */
const LOWEST = 45
export const ROWS = 56

const FFT = 4096
const HOP = RATE * HOP_SECONDS

export const SPEEDS = Array.from({ length: 23 }, (_, i) => 0.8 + i * 0.02)
export const SHIFTS = Array.from({ length: 13 }, (_, i) => i - 6)

/** The app's own cut-offs. */
export const MATCH = 0.55
export const MAYBE = 0.45

export interface Bend {
  /** 1.1 plays 10% faster. */
  speed: number
  /** Semitones. */
  shift: number
  /** Share of the sound that is noise, 0 to 1. */
  noise: number
}

/** A song to search, or the part of one. */
export interface Song {
  /** Picks its figure. */
  id: string
  ground: Ground
  name: string
  artist?: string
  /** Beats per minute; the samples start on a beat. */
  bpm: number
  samples: Float32Array<ArrayBuffer>
  /** Where `samples` begin in the whole song, in seconds. */
  start: number
  /** Where the clip is cut from, in seconds of `samples`. */
  cut: number
}

export function songSeconds(song: Song): number {
  return song.samples.length / RATE
}

function noiseAt(length: number): Float32Array {
  const out = new Float32Array(length)
  let seed = 7
  let slow = 0
  for (let i = 0; i < length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0
    const white = seed / 2147483648
    slow = 0.92 * slow + 0.08 * white
    out[i] = white * 0.35 + slow * 2
  }
  return out
}

/** The level every recording is brought to. */
const LEVEL = 0.16

/** Brings samples to the same level as all others, in place. */
export function even<T extends Float32Array>(samples: T, level = LEVEL): T {
  let sum = 0
  for (const sample of samples) sum += sample * sample
  const gain = level / (Math.sqrt(sum / samples.length) || 1)
  for (let i = 0; i < samples.length; i++) samples[i] *= gain
  return samples
}

/** Which part of a song to bend, and how long the result lasts, in seconds. */
export interface Part {
  from: number
  seconds: number
}

/** The clip a song is searched for with. */
export function bentClip(
  song: Song,
  { speed, shift, noise }: Bend,
  { from, seconds }: Part = { from: song.cut, seconds: CLIP_SECONDS }
): Float32Array<ArrayBuffer> {
  const out = change(song.samples, RATE, from, seconds, speed, shift)
  even(out, LEVEL * (1 - noise))
  if (noise > 0) {
    const hiss = even(noiseAt(out.length), LEVEL * noise)
    for (let i = 0; i < out.length; i++) out[i] += hiss[i]
  }
  return out
}

const WINDOW = Float32Array.from(
  { length: FFT },
  (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT)
)

export interface Picture {
  columns: number
  /** Loudness per semitone, column by column, 0 to 1. For drawing. */
  shade: Float32Array<ArrayBuffer>
  /** The same with each spot compared to its neighbours. For matching. */
  detail: Float32Array<ArrayBuffer>
}

export function picture(samples: Float32Array): Picture {
  const columns = Math.ceil(samples.length / HOP)
  const shade = new Float32Array(columns * ROWS)
  const detail = new Float32Array(columns * ROWS)
  const re = new Float32Array(FFT)
  const im = new Float32Array(FFT)
  for (let c = 0; c < columns; c++) {
    const start = Math.round((c + 0.5) * HOP - FFT / 2)
    for (let i = 0; i < FFT; i++) re[i] = (samples[start + i] ?? 0) * WINDOW[i]
    im.fill(0)
    fourier(re, im)
    const row = shade.subarray(c * ROWS, (c + 1) * ROWS)
    for (let r = 0; r < ROWS; r++) {
      const low = (440 * 2 ** ((LOWEST + r - 0.5 - 69) / 12) * FFT) / RATE
      const high = (440 * 2 ** ((LOWEST + r + 0.5 - 69) / 12) * FFT) / RATE
      let peak = 0
      for (let k = Math.round(low); k <= Math.max(Math.round(low), Math.floor(high)); k++) {
        peak = Math.max(peak, Math.hypot(re[k], im[k]))
      }
      row[r] = Math.min(1, Math.log1p(peak * 0.175) / 4.2)
    }
    for (let r = 0; r < ROWS; r++) {
      let sum = 0
      let count = 0
      for (let near = Math.max(0, r - 5); near <= Math.min(ROWS - 1, r + 5); near++) {
        sum += row[near]
        count++
      }
      detail[c * ROWS + r] = row[r] - sum / count
    }
  }
  return { columns, shade, detail }
}

/** How alike a clip and a stretch of a song are: 1 is identical, 0 unrelated. */
function fit(
  clip: Picture,
  song: Picture,
  from: number,
  speed: number,
  shift: number,
  every: number
): number {
  let cross = 0
  let clipPower = 0
  let songPower = 0
  const low = Math.max(0, shift)
  const high = Math.min(ROWS, ROWS + shift)
  for (let c = 0; c < clip.columns; c += every) {
    const column = Math.round(from + c * speed)
    if (column >= song.columns) break
    const a = c * ROWS
    const b = column * ROWS - shift
    for (let r = low; r < high; r++) {
      const x = clip.detail[a + r]
      const y = song.detail[b + r]
      cross += x * y
      clipPower += x * x
      songPower += y * y
    }
  }
  return cross / Math.sqrt(clipPower * songPower + 1e-9)
}

export interface Found {
  song: number
  /** Where the clip starts in the song's samples, in seconds. */
  from: number
  speed: number
  shift: number
  fit: number
  /** The best fit of each song. */
  fits: number[]
  /** The best fit in the winning song for each shift (row) and speed (column). */
  grid: Float32Array<ArrayBuffer>
}

/** Slides the clip along every song at every speed and pitch. */
export function match(clip: Picture, songs: Picture[]): Found {
  const results = songs.map((song, index) => {
    const grid = new Float32Array(SPEEDS.length * SHIFTS.length)
    let best = { song: index, from: 0, speed: 1, shift: 0, fit: -1 }
    SHIFTS.forEach((shift, row) => {
      SPEEDS.forEach((speed, column) => {
        const last = song.columns - (clip.columns - 1) * speed
        let top = 0
        for (let from = 0; from <= last; from += 2) {
          const now = fit(clip, song, from, speed, shift, 3)
          if (now > top) top = now
          if (now > best.fit) best = { song: index, from, speed, shift, fit: now }
        }
        grid[row * SPEEDS.length + column] = top
      })
    })
    const rough = best
    best = { ...rough, fit: -1 }
    for (let speed = rough.speed - 0.02; speed < rough.speed + 0.021; speed += 0.01) {
      for (let from = Math.max(0, rough.from - 3); from <= rough.from + 3; from++) {
        const now = fit(clip, song, from, speed, rough.shift, 1)
        if (now > best.fit) best = { ...best, from, speed, fit: now }
      }
    }
    return { ...best, grid }
  })
  const top = results.reduce((a, b) => (b.fit > a.fit ? b : a))
  return { ...top, from: top.from * HOP_SECONDS, fits: results.map((result) => result.fit) }
}

/** Comes before any request. */
export interface BenchSetup {
  songs: Song[]
}

export interface BenchRequest {
  id: number
  song: number
  bend: Bend
  /** The usual clip if left out. Only its first seconds are matched, as with any clip. */
  part?: Part
}

export interface BenchResult {
  samples: Float32Array<ArrayBuffer>
  clip: Picture
  found: Found
}
