/** Plays a recording at another tempo without changing its key. */

import { breather } from "@/lib/breather"

/** Seconds in each of the short pieces it is put together from. */
const PIECE = 0.07
/** How far a piece may move to fit the one before, in seconds. */
const REACH = 0.012
/** Samples skipped in the first, rough search for that. */
const ROUGH = 6

/** `speed` is seconds of the recording per second of the result. The result keeps to that
 * all the way, so that it stays in step with whatever has that tempo. */
export function stretch(context: BaseAudioContext, sound: AudioBuffer, speed: number) {
  return warp(context, sound, sound.duration / speed, (time) => time * speed)
}

/** Plays `seconds` of a recording at a changing tempo. `place` is the recording's time for a
 * time in the result. Over the last `settle` seconds it comes to keep to that exactly, so that
 * the recording itself can take over. */
export async function warp(
  context: BaseAudioContext,
  sound: AudioBuffer,
  seconds: number,
  place: (time: number) => number,
  settle = 0
): Promise<AudioBuffer> {
  const rate = sound.sampleRate
  const half = Math.round((PIECE * rate) / 2)
  const reach = Math.round(REACH * rate)
  const channels = Array.from({ length: sound.numberOfChannels }, (_, c) => sound.getChannelData(c))
  const [lead] = channels
  const out = context.createBuffer(channels.length, Math.max(1, Math.round(seconds * rate)), rate)
  const window = Float32Array.from({ length: 2 * half }, (_, i) => {
    return 0.5 - 0.5 * Math.cos((Math.PI * i) / half)
  })

  /** How well what starts at `at` continues what starts at `from`. */
  const alike = (from: number, at: number, skip: number) => {
    let both = 0
    let own = 1e-9
    for (let i = 0; i < half; i += skip) {
      const b = lead[at + i] ?? 0
      both += (lead[from + i] ?? 0) * b
      own += b * b
    }
    return both / Math.sqrt(own)
  }
  const best = (from: number, middle: number, far: number, step: number) => {
    let where = middle
    let most = -Infinity
    for (let at = middle - far; at <= middle + far; at += step) {
      const value = alike(from, at, step)
      if (value > most) {
        most = value
        where = at
      }
    }
    return where
  }

  const rest = breather()
  let before: number | null = null
  // Each piece is centred on its moment, so the first one starts half a piece early.
  for (let to = -half; to < out.length; to += half) {
    const wanted = Math.round(place((to + half) / rate) * rate) - half
    let at = wanted
    if (before !== null) {
      // The last third of settling is exact.
      const left = settle ? Math.max(0, (out.length - to) / (settle * rate) - 1 / 3) * 1.5 : 1
      const far = Math.round(reach * Math.min(1, left))
      const rough: number = best(before + half, wanted, far, ROUGH)
      at = best(before + half, rough, Math.min(ROUGH, far), 1)
    }
    channels.forEach((samples, c) => {
      const target = out.getChannelData(c)
      for (let i = Math.max(0, -to); i < 2 * half && to + i < out.length; i++) {
        target[to + i] += (samples[at + i] ?? 0) * window[i]
      }
    })
    before = at
    await rest()
  }
  return out
}
