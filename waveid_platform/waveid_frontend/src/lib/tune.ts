/** Finds how far two recordings are apart by which notes sound when. Slower than comparing
 * where notes start, but it still works where a remix has put other drums under the song. */

import { fourier } from "@/lib/fft"
import { mono } from "@/lib/loudness"
import { breather } from "@/lib/breather"

const SIZE = 2048
/** Seconds between readings. */
const HOP = 0.01
const LOWEST = 110
/** Steps in an octave, and all of them. */
const OCTAVE = 24
const NOTES = 5 * OCTAVE
/** Steps either side of a note that its level is measured against. */
const NEAR = 8
/** The furthest the speed given may be out, and the steps in which that is searched. */
const RATE_REACH = 0.025
const RATE_STEP = 0.0025
/** The least the notes must agree to count. Other parts of the same songs stayed below. */
const AGREED = 0.12

/** The level of every note at every reading, one reading after the other. */
async function score(sound: AudioBuffer, pitch: number, rest: () => Promise<void>) {
  const all = mono(sound)
  const rate = sound.sampleRate / 2
  const readings = Math.max(0, Math.floor((all.length / 2 - SIZE) / (HOP * rate)))
  const out = new Float32Array(readings * NOTES)
  const window = Float32Array.from({ length: SIZE }, (_, i) => {
    return 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / SIZE)
  })
  const bins = Array.from({ length: NOTES }, (_, n) => {
    return ((LOWEST * 2 ** (n / OCTAVE)) / pitch / rate) * SIZE
  })
  const re = new Float32Array(SIZE)
  const im = new Float32Array(SIZE)
  const level = new Float32Array(NOTES)
  const read = (into: Float32Array, reading: number) => {
    const from = 2 * Math.round(reading * HOP * rate)
    for (let i = 0; i < SIZE; i++) into[i] = (all[from + 2 * i] + all[from + 2 * i + 1]) * window[i]
  }
  /** One transform does two readings, the second as the imaginary part. */
  const power = (bin: number, second: boolean) => {
    const back = SIZE - bin
    return second
      ? ((im[bin] + im[back]) ** 2 + (re[back] - re[bin]) ** 2) / 4
      : ((re[bin] + re[back]) ** 2 + (im[bin] - im[back]) ** 2) / 4
  }
  for (let r = 0; r < readings; r++) {
    const second = r % 2 === 1
    if (!second) {
      read(re, r)
      if (r + 1 < readings) read(im, r + 1)
      else im.fill(0)
      fourier(re, im)
    }
    for (let n = 0; n < NOTES; n++) {
      const low = Math.floor(bins[n])
      const part = bins[n] - low
      level[n] = Math.log(power(low, second) * (1 - part) + power(low + 1, second) * part + 1e-3)
    }
    // Drums and hiss raise all notes near each other alike.
    for (let n = 0; n < NOTES; n++) {
      const first = Math.max(0, n - NEAR)
      const last = Math.min(NOTES - 1, n + NEAR)
      let sum = 0
      for (let i = first; i <= last; i++) sum += level[i]
      out[r * NOTES + n] = Math.max(0, level[n] - sum / (last - first + 1))
    }
    await rest()
  }
  // What sounds all the time says nothing about when.
  for (let n = 0; n < NOTES; n++) {
    let sum = 0
    for (let r = 0; r < readings; r++) sum += out[r * NOTES + n]
    for (let r = 0; r < readings; r++) out[r * NOTES + n] -= sum / readings
  }
  return out
}

/** The middle of the clip should be `place` seconds into `track`, give or take `reach`, at
 * about `rate`. Gives how many seconds later in the track it really is, and the speed, or
 * null if they can't be told. `pitches` are how many times as high the clip may sound. */
export async function followTune(
  clip: AudioBuffer,
  track: AudioBuffer,
  rate: number,
  place: number,
  reach: number,
  pitches: number[]
): Promise<{ late: number; rate: number; agreement: number } | null> {
  const rest = breather()
  const heard = await score(clip, 1, rest)
  const readings = heard.length / NOTES
  if (!readings) return null
  // Readings are short, and count from where they begin.
  const middle = clip.duration / 2 / HOP
  const far = Math.round(reach / HOP)

  let best = { agreement: 0, lag: 0, speed: rate }
  for (const pitch of new Set(pitches)) {
    const song = await score(track, pitch, rest)
    const length = song.length / NOTES
    const fit = (speed: number, lag: number, skip: number) => {
      // Turning about the middle, so that the speed hardly changes the lag.
      const from = place / HOP - middle * speed + lag
      let both = 0
      let a = 1e-9
      let b = 1e-9
      for (let r = 0; r < readings; r += skip) {
        const at = Math.round(from + r * speed)
        if (at < 0 || at >= length) continue
        for (let i = r * NOTES, j = at * NOTES, end = i + NOTES; i < end; i++, j++) {
          both += heard[i] * song[j]
          a += heard[i] * heard[i]
          b += song[j] * song[j]
        }
      }
      return both / Math.sqrt(a * b)
    }
    const search = async (speeds: number[], lags: number[], skip: number, start = best) => {
      let top = { ...start, agreement: 0 }
      for (const speed of speeds) {
        for (const lag of lags) {
          const agreement = fit(speed, lag, skip)
          if (agreement > top.agreement) top = { agreement, lag, speed }
          await rest()
        }
      }
      return top
    }
    const range = (from: number, to: number, step: number) =>
      Array.from({ length: Math.floor((to - from) / step + 1e-6) + 1 }, (_, i) => from + i * step)
    const speeds = range(-RATE_REACH, RATE_REACH, RATE_STEP).map((change) => rate * (1 + change))
    const rough = await search(speeds, range(-far, far, 3), 5)
    const { speed, lag } = rough
    const finer = range(-RATE_STEP, RATE_STEP, RATE_STEP / 4).map((change) => speed + change)
    const fine = await search(finer, range(lag - 3, lag + 3, 1), 2, rough)
    if (fine.agreement > best.agreement) best = fine
  }
  if (best.agreement < AGREED) return null
  const { speed, lag, agreement } = best
  return { late: lag * HOP, rate: speed, agreement }
}
