/** Decode a clip and the matching stretch of a track so they can play in step. */

import { getTrackAudioUrl } from "@/lib/api"

export interface Lane {
  buffer: AudioBuffer
  peaks: number[]
}

export type PlayTarget = "both" | "clip" | "reference"

const BARS = 120

let context: AudioContext | null = null
export function audioContext(): AudioContext {
  context ??= new AudioContext()
  return context
}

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

export async function loadClip(file: File): Promise<Lane> {
  const buffer = await audioContext().decodeAudioData(await file.arrayBuffer())
  return { buffer, peaks: peaksOf(buffer) }
}

/** Only the stretch is downloaded and decoded: a whole hour-long track would not fit
 * in the browser's memory. */
export async function loadStretch(
  trackId: string,
  start: number,
  duration: number,
  signal: AbortSignal
): Promise<Lane> {
  // The clip can begin before the track does; that part is silence.
  const from = Math.max(start, 0)
  const url = getTrackAudioUrl(trackId, from, Math.max(start + duration - from, 0.1))
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error("Could not load the reference audio.")
  const part = await audioContext().decodeAudioData(await response.arrayBuffer())
  const buffer = slice(part, start - from, duration)
  return { buffer, peaks: peaksOf(buffer) }
}
