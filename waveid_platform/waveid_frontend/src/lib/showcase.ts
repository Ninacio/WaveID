import { useCallback, useEffect, useRef, useState } from "react"

import { audioContext, audioOutput } from "@/lib/audio"
import { CLIP_SECONDS, MAYBE, RATE, type Bend, type Song } from "@/lib/bench"
import { bendAndMatch } from "@/lib/bench-client"
import { benchSongs } from "@/lib/bench-songs"
import { stopPreview } from "@/lib/preview"

/** The show at the top of the home page: each song is played bent, found again by the real
 * matcher from what has been heard, and then goes on as the original from the same moment. */

/** Where in each part the clip begins, in seconds: early, so that the original still fits. */
const FROM = 1
/** Seconds of the clip, a little more than the matcher needs. */
const BENT = 3.7
const ORIGINAL = 4.2
const CROSSFADE = 0.35
const VOLUME = 1.1
/** Far enough apart that nobody takes them for the original. */
const BENDS: Bend[] = [
  { speed: 1.2, shift: 4, noise: 0.1 },
  { speed: 0.82, shift: -4, noise: 0 },
  { speed: 1.12, shift: -5, noise: 0.15 },
  { speed: 0.88, shift: 5, noise: 0 },
]

export interface Named {
  song: Song
  /** The place in the whole song, in seconds. */
  at: number
}

export interface Show {
  phase: "idle" | "loading" | "clip" | "original" | "done"
  /** How the clip playing was changed. */
  bend: Bend | null
  /** What the matcher makes of it; null until it has heard enough. */
  now: Named | null
  /** Everything named so far. */
  named: Named[]
  /** How many songs there are to name. */
  total: number
  /** Beats per minute of what is playing. */
  bpm: number | null
}

const IDLE: Show = { phase: "idle", bend: null, now: null, named: [], total: 0, bpm: null }

let current: (() => void) | null = null

/** For anything else on the page that is about to make a sound. */
export function stopShow() {
  current?.()
}

/** Waits for a moment of the audio clock. */
function until(time: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    const wait = Math.max(0, time - audioContext().currentTime) * 1000
    const timer = window.setTimeout(resolve, wait)
    signal.addEventListener("abort", () => {
      window.clearTimeout(timer)
      reject(signal.reason)
    })
  })
}

export function useShow() {
  const [show, setShow] = useState(IDLE)
  const running = useRef<AbortController | null>(null)
  /** The song's time at a moment of the audio clock, and its tempo. */
  const place = useRef<{ zero: number; from: number; rate: number; bpm: number } | null>(null)

  const stop = useCallback(() => {
    if (!running.current) return
    running.current.abort()
    running.current = null
    place.current = null
    setShow(IDLE)
  }, [])

  const play = useCallback(async () => {
    stopShow()
    stopPreview()
    const abort = new AbortController()
    const { signal } = abort
    running.current = abort
    current = stop
    setShow({ ...IDLE, phase: "loading" })
    const context = audioContext()

    /** Plays samples from a moment on, until they end or everything stops. */
    const sound = (samples: Float32Array<ArrayBuffer>, at: number) => {
      const buffer = context.createBuffer(1, samples.length, RATE)
      buffer.copyToChannel(samples, 0)
      const source = context.createBufferSource()
      const gain = context.createGain()
      const end = at + buffer.duration
      source.buffer = buffer
      gain.gain.setValueAtTime(0, at)
      gain.gain.linearRampToValueAtTime(VOLUME, at + CROSSFADE)
      gain.gain.setValueAtTime(VOLUME, end - CROSSFADE)
      gain.gain.linearRampToValueAtTime(0, end)
      source.connect(gain).connect(audioOutput())
      source.start(at)
      signal.addEventListener("abort", () => {
        gain.gain.cancelScheduledValues(0)
        gain.gain.setTargetAtTime(0, context.currentTime, 0.05)
        source.stop(context.currentTime + 0.3)
      })
      return end
    }

    try {
      await context.resume()
      const songs = await benchSongs()
      signal.throwIfAborted()
      const hear = (i: number) =>
        bendAndMatch(i, BENDS[i % BENDS.length], { from: FROM, seconds: BENT })
      const named: Named[] = []
      let next = hear(0)
      let at = 0
      for (let i = 0; i < songs.length; i++) {
        const bend = BENDS[i % BENDS.length]
        const { samples, found } = await next
        signal.throwIfAborted()
        if (i + 1 < songs.length) next = hear(i + 1)

        at = Math.max(at - CROSSFADE, context.currentTime + 0.05)
        const clipEnd = sound(samples, at)
        place.current = { zero: at, from: FROM, rate: bend.speed, bpm: songs[i].bpm }
        setShow((before) => ({
          ...before,
          phase: "clip",
          bend,
          now: null,
          total: songs.length,
          bpm: songs[i].bpm * bend.speed,
        }))
        // The matcher had no more than this to go on, so it doesn't speak up any sooner.
        await until(at + CLIP_SECONDS, signal)
        if (found.fit < MAYBE) {
          await until(clipEnd, signal)
          at = clipEnd
          continue
        }
        const song = songs[found.song]
        const now = { song, at: song.start + found.from }
        named.push(now)
        setShow((before) => ({ ...before, now, named: [...named] }))

        // The original takes over where the matcher says the clip has got to.
        const over = clipEnd - CROSSFADE
        const from = found.from + (over - at) * found.speed
        const first = Math.round(from * RATE)
        const original = song.samples.slice(first, first + Math.round(ORIGINAL * RATE))
        const originalEnd = sound(original, over)
        await until(over, signal)
        place.current = { zero: over, from, rate: 1, bpm: song.bpm }
        setShow((before) => ({ ...before, phase: "original", bpm: song.bpm }))
        await until(originalEnd - CROSSFADE, signal)
        at = originalEnd
      }
      await until(at, signal)
      place.current = null
      running.current = null
      setShow((before) => ({ ...before, phase: "done", bend: null, now: null, bpm: null }))
    } catch (error) {
      if (signal.aborted) return
      console.error(error)
      stop()
    }
  }, [stop])

  useEffect(
    () => () => {
      running.current?.abort()
      if (current === stop) current = null
    },
    [stop]
  )

  /** How far through a beat the sound is, 0 to 1. Every part starts on a beat. */
  const beat = useCallback((): number | null => {
    if (!place.current) return null
    const { zero, from, rate, bpm } = place.current
    const context = audioContext()
    const time = context.currentTime - (context.outputLatency || 0) - zero
    const beats = ((from + time * rate) * bpm) / 60
    return beats - Math.floor(beats)
  }, [])

  return { show, play, stop, beat }
}
