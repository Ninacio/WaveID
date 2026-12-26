import { audioContext, audioOutput } from "@/lib/audio"
import { restOfMp3 } from "@/lib/cut"
import { placeOf } from "@/lib/seam"

/** The most the browser can be wrong about where it is in a file, in seconds. */
const ASTRAY = 1
/** How much faster or slower a deck runs, unheard, to get into step. */
const NUDGE = 0.08
/** Close enough that two copies of the same sound add up as one, in seconds. */
const IN_STEP = 0.0005
const TRIES = 4
/** Further out than this, it is quicker to start again. */
const FAR = 0.3
/** How far out it can be once it has been put right, in seconds. */
const NEARLY = 0.15
/** Seconds a deck is likely to take to start. */
const START = 0.25
/** Seconds until a change of speed has gone all the way through the browser. */
const THROUGH = 0.35
/** Hz below which is bass, and how far it is turned down, in decibels. */
const BASS = 180
export const NO_BASS = -26

/** Something that is heard, with its bass and volume to turn. */
export interface Channel {
  bass: BiquadFilterNode
  volume: GainNode
}

/** Something that plays the clip. There are two, so that one part of it can go over into
 * another. */
export interface Deck extends Channel {
  audio: HTMLAudioElement
  /** The time in the clip at which what it has loaded begins. */
  begins: number
  /** The length of the clip in seconds, if the browser can't tell. */
  total: number | null
  /** Hears the deck whether it is turned up or not. */
  ear: AnalyserNode
}

export function makeChannel(): Channel {
  const context = audioContext()
  const volume = context.createGain()
  volume.gain.value = 0
  const bass = context.createBiquadFilter()
  bass.type = "lowshelf"
  bass.frequency.value = BASS
  bass.connect(volume).connect(audioOutput())
  return { bass, volume }
}

export function makeDeck(audio: HTMLAudioElement): Deck {
  const context = audioContext()
  const ear = context.createAnalyser()
  ear.fftSize = 32768
  const source = context.createMediaElementSource(audio)
  const channel = makeChannel()
  source.connect(channel.bass)
  source.connect(ear)
  return { ...channel, audio, ear, begins: 0, total: null }
}

export function sleep(seconds: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    const timer = window.setTimeout(resolve, Math.max(0, seconds) * 1000)
    signal.addEventListener("abort", () => {
      window.clearTimeout(timer)
      reject(signal.reason)
    })
  })
}

/** Seconds into the clip. */
export const timeOf = ({ audio, begins }: Deck) => begins + audio.currentTime

/** The length of the clip, in seconds; NaN until it is known. */
export const lengthOf = ({ audio, total }: Deck) => total ?? audio.duration

export function unload({ audio }: Deck) {
  if (audio.src) URL.revokeObjectURL(audio.src)
  audio.removeAttribute("src")
}

/** Gets a deck ready to play `file` from a time on. */
export async function load(deck: Deck, file: File, from: number) {
  const { audio } = deck
  const rest = from > 0 ? await restOfMp3(file, from) : null
  unload(deck)
  audio.src = URL.createObjectURL(rest?.sound ?? file)
  audio.loop = !rest
  deck.begins = rest?.begins ?? 0
  deck.total = rest?.total ?? null
  const into = from - deck.begins
  // The start of the rest is near enough; anywhere else a browser finds in other files.
  if (!rest && into > 0) await seek(audio, into)
}

async function seek(audio: HTMLAudioElement, to: number) {
  await new Promise<void>((resolve) => {
    window.setTimeout(resolve, 3000)
    audio.addEventListener("seeked", () => resolve(), { once: true })
    audio.currentTime = to
  })
}

export function setNow(param: AudioParam, value: number) {
  param.cancelScheduledValues(0)
  param.setValueAtTime(value, audioContext().currentTime)
}

export function fade(gain: GainNode, to: number, seconds: number) {
  const from = audioContext().currentTime
  gain.gain.cancelScheduledValues(0)
  gain.gain.setValueAtTime(gain.gain.value, from)
  gain.gain.linearRampToValueAtTime(to, from + seconds)
}

/** One recording takes over from another. The same music adds up, so the two are faded
 * evenly; different music would dip halfway, so there both stay louder for longer. */
export function cross(
  out: GainNode,
  into: GainNode,
  to: number,
  at: number,
  seconds: number,
  same: boolean
) {
  const steps = 32
  const share = (i: number) => (same ? i / steps : Math.sin((i / steps) * (Math.PI / 2)))
  const start = out.gain.value
  const curve = (value: (i: number) => number) =>
    Float32Array.from({ length: steps + 1 }, (_, i) => value(i))
  setNow(out.gain, start)
  setNow(into.gain, 0)
  out.gain.setValueCurveAtTime(
    curve((i) => start * share(steps - i)),
    at,
    seconds
  )
  into.gain.setValueCurveAtTime(
    curve((i) => to * share(i)),
    at,
    seconds
  )
}

/** The bass goes from one to the other: two at once is mud. */
export function swapBass(out: Channel, into: Channel, at: number, seconds: number) {
  const turn = ({ gain }: BiquadFilterNode, from: number, to: number) => {
    setNow(gain, from)
    gain.setValueAtTime(from, at)
    gain.linearRampToValueAtTime(to, at + seconds)
  }
  turn(out.bass, 0, NO_BASS)
  turn(into.bass, NO_BASS, 0)
}

/** What to add to a time of the context to get the deck's place in `clip`, which is the
 * clip from `from` on. The browser only roughly knows, so listen for it. */
export async function placeDeck(
  deck: Deck,
  clip: AudioBuffer,
  from: number,
  signal: AbortSignal,
  astray = ASTRAY
): Promise<number> {
  const { ear } = deck
  const context = audioContext()
  const heard = new Float32Array(ear.fftSize)
  const length = heard.length / context.sampleRate
  // All that it hears has to be from the loaded part.
  await sleep(from + length + 0.15 - timeOf(deck), signal)
  ear.getFloatTimeDomainData(heard)
  const began = context.currentTime - length
  const guess = timeOf(deck) - from - length
  return (placeOf(heard, clip, guess, astray) ?? guess) - began
}

/** Starts a deck unheard, and gets it to be `ahead` of the context's time in `clip`. Browsers
 * start late by as much as they like, so it then runs a little fast or slow until it fits. */
export async function cue(
  deck: Deck,
  file: File,
  clip: AudioBuffer,
  from: number,
  ahead: number,
  signal: AbortSignal
) {
  const context = audioContext()
  const { audio, ear } = deck
  setNow(deck.volume.gain, 0)
  setNow(deck.bass.gain, 0)
  // It may have to be where the loaded part has yet to begin.
  await sleep(-(context.currentTime + ahead), signal)
  let early = START
  const begin = async () => {
    await load(deck, file, from + Math.max(0, context.currentTime + early + ahead))
    signal.throwIfAborted()
    await audio.play()
  }
  await begin()
  const settled = ear.fftSize / context.sampleRate + THROUGH
  let astray = ASTRAY
  try {
    for (let i = 0; i < TRIES; i++) {
      await sleep(settled, signal)
      const late = ahead - (await placeDeck(deck, clip, from, signal, astray))
      if (Math.abs(late) < IN_STEP) return
      if (Math.abs(late) > FAR) {
        early += late
        await begin()
        continue
      }
      astray = NEARLY
      // Unheard, so its pitch doesn't matter, and keeping it would take time to settle.
      audio.preservesPitch = false
      audio.playbackRate = 1 + Math.sign(late) * NUDGE
      await sleep(Math.abs(late) / NUDGE, signal)
      audio.playbackRate = 1
    }
    await sleep(settled, signal)
  } finally {
    audio.playbackRate = 1
  }
}
