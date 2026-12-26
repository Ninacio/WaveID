import { fourier } from "@/lib/fft"

/** Works out how fast a piece of music is, in beats per minute. */

export const TEMPO_RATE = 11025

const FFT = 512
const HOP = 128
const FRAMES_PER_SECOND = TEMPO_RATE / HOP
const BANDS = 24
const SLOWEST = 70
const FASTEST = 180
/** The least the beat must repeat for there to be one. */
const STEADY = 0.12
/** The least the level must vary: music is above 1, a held note near 0. */
const FAINTEST = 0.05

/** How strongly something starts in each frame: the rise in level, over all pitches. */
function onsets(samples: Float32Array): Float32Array {
  const frames = Math.max(0, Math.floor((samples.length - FFT) / HOP) + 1)
  const out = new Float32Array(frames)
  const window = Float32Array.from(
    { length: FFT },
    (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT)
  )
  // Band edges in FFT bins, evenly spaced to the ear.
  const edges = Array.from({ length: BANDS + 1 }, (_, i) =>
    Math.round(1 + (FFT / 2 - 1) * ((40 ** (i / BANDS) - 1) / 39))
  )
  const re = new Float32Array(FFT)
  const im = new Float32Array(FFT)
  let before = new Float32Array(BANDS)
  let now = new Float32Array(BANDS)
  for (let f = 0; f < frames; f++) {
    for (let i = 0; i < FFT; i++) re[i] = samples[f * HOP + i] * window[i]
    im.fill(0)
    fourier(re, im)
    let rise = 0
    for (let b = 0; b < BANDS; b++) {
      let power = 0
      const end = Math.max(edges[b] + 1, edges[b + 1])
      for (let k = edges[b]; k < end; k++) power += re[k] * re[k] + im[k] * im[k]
      now[b] = Math.log1p(20 * Math.sqrt(power / (end - edges[b])))
      rise += Math.max(0, now[b] - before[b])
    }
    out[f] = f ? rise : 0
    ;[before, now] = [now, before]
  }
  // Keep what stands out from the half second around it.
  const reach = Math.round(FRAMES_PER_SECOND / 4)
  const sums = new Float64Array(frames + 1)
  for (let f = 0; f < frames; f++) sums[f + 1] = sums[f] + out[f]
  return out.map((value, f) => {
    const from = Math.max(0, f - reach)
    const to = Math.min(frames, f + reach + 1)
    return Math.max(0, value - (sums[to] - sums[from]) / (to - from))
  })
}

/** Beats per minute, or null if there is no steady beat to follow. */
export function tempo(samples: Float32Array): number | null {
  const starts = onsets(samples)
  if (starts.length < FRAMES_PER_SECOND * 6) return null
  const mean = starts.reduce((sum, value) => sum + value, 0) / starts.length
  const signal = starts.map((value) => value - mean)
  const longest = Math.ceil((8 * 60 * FRAMES_PER_SECOND) / SLOWEST) + 2
  const same = new Float32Array(longest)
  for (let lag = 0; lag < longest; lag++) {
    const end = signal.length - lag
    if (end <= 0) break
    for (let i = 0; i < end; i++) same[lag] += signal[i] * signal[i + lag]
    same[lag] /= end
  }
  if (same[0] < FAINTEST) return null
  const at = (lag: number) => {
    const low = Math.floor(lag)
    return (same[low] + (same[low + 1] - same[low]) * (lag - low)) / same[0]
  }

  let best = 0
  let found: number | null = null
  for (let bpm = SLOWEST; bpm <= FASTEST; bpm += 0.25) {
    const beat = (60 * FRAMES_PER_SECOND) / bpm
    // A real beat still lines up with itself several beats on.
    const repeats = (at(beat) + at(2 * beat) + at(4 * beat) + at(8 * beat)) / 4
    // Twice or half the speed fits nearly as well; prefer the one people would tap.
    const natural = Math.exp(-0.5 * (Math.log2(bpm / 118) / 0.75) ** 2)
    if (repeats > STEADY && repeats * natural > best) {
      best = repeats * natural
      found = bpm
    }
  }
  return found
}
