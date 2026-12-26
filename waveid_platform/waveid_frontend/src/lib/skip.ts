/** Works out how a clip goes from one part of itself to another like a DJ would: the new part
 * comes in on the beat, at the tempo of the old one, and eases back into its own. */

import { audioContext } from "@/lib/audio"
import type { BeatMatch, matchBeats } from "@/lib/beat-match"
import { loadClip } from "@/lib/compare-audio"
import { lengthOf, placeDeck, timeOf, type Deck } from "@/lib/deck"
import { noteStarts } from "@/lib/line-up"
import { handover } from "@/lib/seam"
import { warp } from "@/lib/stretch"
import { TEMPO_RATE } from "@/lib/tempo"

/** Seconds of each part to find the beat in. */
const HEARD = 20
/** Seconds it takes to work all this out. */
const READY = 1.6
/** The most of the new part that may be skipped to find drums that go with the old ones. */
const CHOICE = 4
/** Beats to go over in: about four seconds of them. */
const BEATS = [16, 8, 4, 2]
const LONGEST = 5
/** How long without a beat to go by, in seconds. */
const SOFT = 4
/** The shortest, for a clip that is about to end. */
const SHORTEST = 0.6
/** Seconds in which the stretched sound becomes the sound itself. */
const SETTLE = 1

export interface Skip {
  /** When it begins, by the context's clock, and how long the two are heard together. */
  at: number
  seconds: number
  /** When the bass changes over, in seconds after `at`, and how long that takes. */
  bass: number
  turn: number
  /** What to play from then on: the new part at the old one's tempo, if it has another. */
  eased: AudioBuffer | null
  /** Where in the new part to start, and from where it runs at its own speed. */
  start: number
  after: number
  /** When it does so, in seconds after `at`. */
  easedBy: number
}

/** The samples the beat is found in. */
async function forBeats(sound: AudioBuffer): Promise<Float32Array> {
  const seconds = Math.min(HEARD, sound.duration)
  const context = new OfflineAudioContext(1, Math.ceil(seconds * TEMPO_RATE), TEMPO_RATE)
  const source = context.createBufferSource()
  source.buffer = sound
  source.connect(context.destination)
  source.start()
  return (await context.startRendering()).getChannelData(0)
}

async function askForBeats(...question: Parameters<typeof matchBeats>): Promise<BeatMatch | null> {
  const worker = new Worker(new URL("../workers/beat-match.worker.ts", import.meta.url), {
    type: "module",
  })
  try {
    return await new Promise<BeatMatch | null>((resolve, reject) => {
      worker.onmessage = ({ data }: MessageEvent<BeatMatch | null>) => resolve(data)
      worker.onerror = reject
      worker.postMessage(question)
    })
  } finally {
    worker.terminate()
  }
}

/** `next` is the loaded part of the clip to go to. */
export async function planSkip(
  file: File,
  deck: Deck,
  next: AudioBuffer,
  signal: AbortSignal
): Promise<Skip> {
  const context = audioContext()
  /** On a sample, so that one sound can follow another without a click. */
  const whole = (time: number) => Math.round(time * context.sampleRate) / context.sampleRate
  const from = Math.max(0, timeOf(deck) - 1)
  const now = await loadClip(file, from, HEARD + 2)
  signal.throwIfAborted()
  const ahead = await placeDeck(deck, now, from, signal)
  /** What can be spared of a short clip. */
  const share = next.duration / 4
  const soon = context.currentTime + ahead + READY
  const choice = Math.min(CHOICE, next.duration / 8)
  const match = await askForBeats(await forBeats(now), await forBeats(next), soon, choice).catch(
    () => null
  )
  signal.throwIfAborted()
  /** Seconds until the clip ends, and begins again. */
  const left = (at: number) => lengthOf(deck) - timeOf(deck) - (at - context.currentTime)

  const beats = match && BEATS.find((n) => n * match.beat <= Math.min(LONGEST, share))
  if (match && beats) {
    const { speed, beat } = match
    let { from: leave, to } = match
    const seconds = beats * beat
    const easing = 1 + 20 * Math.abs(speed - 1)
    const easedBy = whole(seconds + easing + SETTLE)
    // The new part's time for a time after the start.
    const place = (time: number) => {
      const easy = Math.min(easing, Math.max(0, time - seconds))
      const own = Math.max(0, time - seconds - easing)
      return speed * (time - own) + ((1 - speed) * easy ** 2) / (2 * easing) + own
    }
    const same = Math.abs(speed - 1) < 5e-4
    const late = () => leave - ahead < context.currentTime + 0.1
    while (late()) {
      leave += beat
      to += beat * speed
    }
    const eased = same
      ? null
      : await warp(context, next, easedBy, (time) => to + place(time), SETTLE)
    signal.throwIfAborted()
    // A bar later the drums go together just as well.
    while (late()) leave += 4 * beat
    const at = whole(leave - ahead)
    if (left(at) > seconds + 0.2) {
      return {
        at,
        seconds,
        bass: seconds / 2,
        turn: beat / 2,
        eased,
        start: to,
        after: to + place(easedBy),
        easedBy,
      }
    }
  }

  const starts = noteStarts(next.getChannelData(0), next.sampleRate)
  const start = handover(starts, starts, 0.1, Math.min(1, choice))
  const at = context.currentTime + 0.1
  const seconds = Math.max(SHORTEST, Math.min(SOFT, share, left(at) - 0.2))
  return {
    at,
    seconds,
    bass: seconds / 2 - seconds / 8,
    turn: seconds / 4,
    eased: null,
    start,
    after: start + seconds,
    easedBy: seconds,
  }
}
