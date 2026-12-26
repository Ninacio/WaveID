/** Finds how to bring in one piece of music on the beat of another, the way a DJ does. */

import { fourier } from "@/lib/fft"
import { tempo, TEMPO_RATE } from "@/lib/tempo"

const FFT = 512
const HOP = 64
/** Readings per second. */
const PACE = TEMPO_RATE / HOP
/** Edges of the bass, the middle and the top, in Hz: roughly kick, snare and hi-hat. */
const EDGES = [30, 160, 2000, 5400]
const KICK = 2
/** The most the speed may change. More than this is heard as a different song. */
const FURTHEST = 0.12
/** One tempo is often counted at twice or half the other, or in threes against its twos. */
const FOLDS = [1, 2, 0.5, 1.5, 2 / 3]
/** The beats that must fall together, and the places in each that are compared. */
const COMPARED = 16
const PARTS = 4
/** The least a half beat must improve the match by: the beat itself is the safer guess. */
const OFFBEAT = 0.15

export interface BeatMatch {
  /** Seconds of the new piece per second, so that it keeps the other's tempo. */
  speed: number
  /** Seconds between beats, as heard. */
  beat: number
  /** A beat of the first piece, in seconds. */
  from: number
  /** The beat of the new piece that belongs on it. */
  to: number
}

/** How strongly something starts at each moment, in each band. */
function starts(samples: Float32Array): Float32Array[] {
  const frames = Math.max(0, Math.floor((samples.length - FFT) / HOP) + 1)
  const bands = EDGES.slice(1).map(() => new Float32Array(frames))
  const edges = EDGES.map((hz) => Math.max(1, Math.round((hz / TEMPO_RATE) * FFT)))
  const window = Float32Array.from({ length: FFT }, (_, i) => {
    return 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT)
  })
  const re = new Float32Array(FFT)
  const im = new Float32Array(FFT)
  // Compared with a little earlier: neighbours share most of their sound.
  const back = 3
  const levels = bands.map(() => new Float32Array(frames))
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < FFT; i++) re[i] = samples[f * HOP + i] * window[i]
    im.fill(0)
    fourier(re, im)
    bands.forEach((band, b) => {
      let power = 0
      for (let k = edges[b]; k < edges[b + 1]; k++) power += re[k] ** 2 + im[k] ** 2
      levels[b][f] = Math.log1p(20 * Math.sqrt(power / (edges[b + 1] - edges[b])))
      if (f >= back) band[f] = Math.max(0, levels[b][f] - levels[b][f - back])
    })
  }
  for (const band of bands) {
    let sum = 0
    for (const value of band) sum += value * value
    const usual = Math.sqrt(sum / Math.max(1, frames)) || 1
    for (let f = 0; f < frames; f++) band[f] /= usual
  }
  return bands
}

/** The strongest reading within a hair of `at`. */
const near = (band: Float32Array, at: number) => {
  const f = Math.round(at)
  return Math.max(band[f - 1] ?? 0, band[f] ?? 0, band[f + 1] ?? 0)
}

/** Where the beats fall: how many readings apart, and the first of them. */
function beatsOf(bands: Float32Array[], bpm: number): { every: number; first: number } {
  const frames = bands[0].length
  const all = bands[0].map((_, f) => KICK * bands[0][f] + bands[1][f] + 0.5 * bands[2][f])
  let best = { every: 0, first: 0, fit: -1 }
  for (let change = -0.01; change < 0.0101; change += 0.0005) {
    const every = (60 * PACE) / (bpm * (1 + change))
    for (let first = 0; first < every; first++) {
      let sum = 0
      let count = 0
      for (let at = first; at < frames; at += every, count++) sum += near(all, at)
      if (count && sum / count > best.fit) best = { every, first, fit: sum / count }
    }
  }
  return best
}

/** `now` is what is playing, and it can change from `soon` seconds on. `next` is what is to
 * come in, within its first `choice` seconds. Both are mono, at `TEMPO_RATE`. Null if either
 * has no steady beat, or theirs are too far apart. */
export function matchBeats(
  now: Float32Array,
  next: Float32Array,
  soon: number,
  choice: number
): BeatMatch | null {
  const slow = tempo(now)
  const other = tempo(next)
  if (!slow || !other) return null
  const fold = FOLDS.find((times) => Math.abs((slow * times) / other - 1) < FURTHEST)
  if (!fold) return null
  const a = starts(now)
  const b = starts(next)
  const old = beatsOf(a, slow)
  const young = beatsOf(b, other)
  const every = old.every / fold
  const speed = young.every / every

  const leave = old.first + Math.ceil((soon * PACE - old.first) / old.every) * old.every
  /** What the drums do around a beat. */
  const pattern = (bands: Float32Array[], beat: number, step: number) =>
    bands.map((band) =>
      Array.from({ length: COMPARED * PARTS }, (_, i) => {
        const at = beat + ((i - (COMPARED * PARTS) / 2) * step) / PARTS
        return at < 1 || at > band.length - 2 ? null : near(band, at)
      })
    )
  const mine = pattern(a, leave, every)
  const alike = (beat: number) => {
    const theirs = pattern(b, beat, young.every)
    return mine.reduce((total, band, k) => {
      const pairs = band.flatMap((x, i) => {
        const y = theirs[k][i]
        return x === null || y === null ? [] : [[x, y]]
      })
      if (pairs.length < 2 * PARTS) return total
      const meanX = pairs.reduce((sum, [x]) => sum + x, 0) / pairs.length
      const meanY = pairs.reduce((sum, [, y]) => sum + y, 0) / pairs.length
      let both = 0
      let ownX = 1e-9
      let ownY = 1e-9
      for (const [x, y] of pairs) {
        both += (x - meanX) * (y - meanY)
        ownX += (x - meanX) ** 2
        ownY += (y - meanY) ** 2
      }
      return total + (k ? 1 : KICK) * (both / Math.sqrt(ownX * ownY))
    }, 0)
  }
  let to = young.first
  let most = -Infinity
  for (let half = 0; young.first + (half * young.every) / 2 <= choice * PACE; half++) {
    const beat = young.first + (half * young.every) / 2
    const fit = alike(beat) - (half % 2 ? OFFBEAT : 0)
    if (fit > most) {
      most = fit
      to = beat
    }
  }
  // A reading is taken over a stretch of sound, the same for both, so it cancels out.
  return { speed, beat: every / PACE, from: leave / PACE, to: to / PACE }
}
