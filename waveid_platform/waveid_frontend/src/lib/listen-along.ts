import { getTrackAudioUrl } from "@/lib/api"
import { audioContext, audioOutput, audioSpectrum } from "@/lib/audio"
import { BeatFollower } from "@/lib/beat"
import { clipTempo } from "@/lib/clip-tempo"
import { LineUp, noteStarts } from "@/lib/line-up"
import { evenOut, loudestSecond, loudness, mono } from "@/lib/loudness"
import { stopPreview } from "@/lib/preview"

/** Plays a clip while it is being checked, and fades into the original at the same moment
 * of the music whenever a song is found. */

/** Where part of a clip lies in a catalogue track, all in seconds. */
export interface Found {
  track_id: string
  /** The part of the clip. */
  from: number
  to: number
  /** The track's time at `from`. */
  start: number
  /** Track seconds per clip second. */
  rate: number
}

export interface Listening {
  on: boolean
  source: "clip" | "original" | null
  /** Whole seconds into whichever is playing. */
  time: number
  /** Of what is playing: null without a steady beat, undefined until it is known. */
  bpm: number | null | undefined
  /** The browser can't play this kind of file. */
  failed: boolean
}

const STORE = "waveid.listenAlong"
const VOLUME = 0.75
/** Seconds of the clip to hear before the original takes over. */
const LEAD = 2.5
/** The clip is compared with the original this many times in those seconds. */
const LOOKS = 3
/** The most the browser can be wrong about where it is in a file, in seconds. */
const ASTRAY = 1.5
/** Seconds of the original. */
const ORIGINAL = 8
const CROSSFADE = 0.4
/** Seconds to spare for loading. */
const SPARE = 4
/** A set changes tempo as it goes, so it is read again this often. */
const TEMPO_EVERY = 60

export function wantsSound(): boolean {
  try {
    return localStorage.getItem(STORE) === "on"
  } catch {
    return false
  }
}

export function keepSound(on: boolean) {
  try {
    localStorage.setItem(STORE, on ? "on" : "off")
  } catch {
    // Private windows may refuse; it still works for this check.
  }
}

function sleep(seconds: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted()
    const timer = window.setTimeout(resolve, Math.max(0, seconds) * 1000)
    signal.addEventListener("abort", () => {
      window.clearTimeout(timer)
      reject(signal.reason)
    })
  })
}

function fade(gain: GainNode, to: number, seconds: number, from = audioContext().currentTime) {
  gain.gain.cancelScheduledValues(0)
  gain.gain.setValueAtTime(gain.gain.value, from)
  gain.gain.linearRampToValueAtTime(to, from + seconds)
}

export class ListenAlong {
  state: Listening = { on: false, source: null, time: 0, bpm: undefined, failed: false }
  /** How far the check has listened, in seconds. */
  heard = 0

  private file: File
  private url: string
  private clip = new Audio()
  private volume: GainNode | null = null
  private ear: AnalyserNode | null = null
  private listeners = new Set<() => void>()
  private follower = new BeatFollower()
  private followed = 0
  private active = true
  private showing: { id: string; abort: AbortController; done: Promise<void> } | null = null
  /** Context time at which the original would have been at its start. */
  private zero = 0
  private clock = 0
  private back = 0
  private halt = 0
  private tunedAt = -1

  constructor(file: File) {
    this.file = file
    this.url = URL.createObjectURL(file)
    this.clip.loop = true
    this.clip.addEventListener("error", () => {
      if (this.state.on) this.set({ on: false, source: null, failed: true })
    })
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  private set(patch: Partial<Listening>) {
    const now = { ...this.state, ...patch }
    const same = (Object.keys(now) as (keyof Listening)[]).every((k) => now[k] === this.state[k])
    if (same) return
    this.state = now
    this.listeners.forEach((listener) => listener())
  }

  /** Call it from a press, or the browser may refuse to make a sound. */
  async start() {
    if (this.state.on || this.state.failed) return
    this.set({ on: true })
    stopPreview()
    const context = audioContext()
    await Promise.race([context.resume(), new Promise((go) => window.setTimeout(go, 800))])
    if (!this.state.on) return
    if (context.state !== "running") return this.set({ on: false })
    window.clearTimeout(this.halt)
    if (!this.volume) {
      this.volume = context.createGain()
      this.volume.gain.value = 0
      this.ear = context.createAnalyser()
      this.ear.fftSize = 32768
      const clip = context.createMediaElementSource(this.clip)
      clip.connect(this.volume).connect(audioOutput())
      clip.connect(this.ear)
      this.clip.src = this.url
    }
    this.catchUp()
    try {
      await this.clip.play()
    } catch {
      if (this.state.on) this.set({ on: false })
      return
    }
    if (!this.state.on) return this.clip.pause()
    this.follower.reset()
    fade(this.volume, VOLUME, 0.6)
    this.set({ source: "clip" })
    window.clearInterval(this.clock)
    this.clock = window.setInterval(this.tick, 250)
    this.tick()
  }

  stop(seconds = 0.3) {
    this.showing?.abort.abort()
    this.showing = null
    window.clearTimeout(this.back)
    window.clearInterval(this.clock)
    if (this.volume) fade(this.volume, 0, seconds)
    window.clearTimeout(this.halt)
    this.halt = window.setTimeout(() => this.clip.pause(), seconds * 1000 + 50)
    this.tunedAt = -1
    this.set({ on: false, source: null, bpm: undefined })
  }

  dispose() {
    this.stop(0.15)
    window.setTimeout(() => {
      this.clip.removeAttribute("src")
      this.volume?.disconnect()
      this.ear?.disconnect()
      URL.revokeObjectURL(this.url)
    }, 300)
  }

  /** When there is nothing left to check, it falls quiet once the last song has been heard. */
  setActive(active: boolean) {
    this.active = active
    if (!active && !this.showing && this.state.on) this.stop(1.5)
  }

  /** Plays the original of a song that was found. Resolves when it has been heard, or at
   * once if nothing is playing. */
  reveal(found: Found): Promise<void> {
    if (!this.state.source) return Promise.resolve()
    if (this.showing?.id === found.track_id) return this.showing.done
    this.showing?.abort.abort()
    window.clearTimeout(this.back)
    const abort = new AbortController()
    const done = this.show(found, abort.signal)
      .catch(() => undefined)
      .then(() => {
        if (this.showing?.abort !== abort) return
        this.showing = null
        if (!this.active) return this.stop(CROSSFADE)
        // Another song may be waiting, and then the clip would only be heard for a moment.
        this.back = window.setTimeout(this.resume, 250)
      })
    this.showing = { id: found.track_id, abort, done }
    return done
  }

  private async show(found: Found, signal: AbortSignal) {
    const { clip } = this
    const context = audioContext()
    const here = clip.currentTime
    // Already in the song: go straight across. Otherwise hear the clip's version first.
    const inside = here >= found.from && here < found.to - 1 && this.state.source === "clip"
    const room = found.to - found.from - LEAD - ORIGINAL
    const at = inside ? here : found.from + Math.max(0, room * 0.4)
    const trackTime = (clipTime: number) => found.start + (clipTime - found.from) * found.rate

    const first = Math.max(0, trackTime(at) - ASTRAY)
    const url = getTrackAudioUrl(
      found.track_id,
      first,
      2 * ASTRAY + (LEAD + SPARE) * Math.max(1, found.rate) + ORIGINAL
    )
    const response = await fetch(url, { signal })
    if (!response.ok) return
    const original = await context.decodeAudioData(await response.arrayBuffer())
    signal.throwIfAborted()
    if (!inside) await this.jump(at, signal)

    // The browser only roughly knows where it is in a file, so listen for the exact place.
    const ahead = clip.currentTime - context.currentTime
    const ear = this.ear!
    const heard = new Float32Array(ear.fftSize)
    const { sampleRate } = context
    const line = new LineUp(
      noteStarts(original.getChannelData(0), original.sampleRate, found.rate),
      ASTRAY
    )
    let loud = 0
    for (let look = 0; look < LOOKS; look++) {
      await sleep(LEAD / LOOKS, signal)
      ear.getFloatTimeDomainData(heard)
      const began = context.currentTime - heard.length / sampleRate + ahead
      line.add(noteStarts(heard, sampleRate), (trackTime(began) - first) / found.rate)
      loud = Math.max(loud, loudness(heard, sampleRate))
    }
    // A remix over another beat has too few notes in common to be placed by ear. The scan
    // has already matched the two, so go by its place.
    const late = (line.late ?? 0) * found.rate

    const soon = 0.05
    const from = context.currentTime + soon
    const offset = trackTime(from + ahead) + late - first
    const length = Math.min(ORIGINAL, original.duration - Math.max(0, offset))
    if (offset < 0 || length < 2) return
    const source = context.createBufferSource()
    const gain = context.createGain()
    gain.gain.value = 0
    const own = loudestSecond(mono(original, offset, length), original.sampleRate)
    source.buffer = original
    source.connect(gain).connect(audioOutput())
    source.start(from, offset)
    fade(gain, VOLUME * evenOut(own, loud), CROSSFADE, from)
    fade(this.volume!, 0, CROSSFADE, from)
    this.zero = from - offset - first
    const { bpm } = this.state
    this.set({ source: "original", bpm: bpm && bpm / found.rate })
    this.tick()
    try {
      await sleep(length - CROSSFADE, signal)
    } finally {
      fade(gain, 0, CROSSFADE)
      source.stop(context.currentTime + CROSSFADE + 0.05)
    }
  }

  /** Back to the clip, at the part being checked by now. */
  private resume = () => {
    if (!this.state.on || !this.volume) return
    this.catchUp()
    this.follower.reset()
    this.tunedAt = -1
    fade(this.volume, VOLUME, 0.6)
    this.set({ source: "clip", bpm: undefined })
    this.tick()
  }

  private catchUp() {
    const last = this.clip.duration || Infinity
    if (this.heard > this.clip.currentTime + 20 && this.heard < last - 5) {
      this.clip.currentTime = this.heard
    }
  }

  private async jump(to: number, signal: AbortSignal) {
    const { clip } = this
    if (this.state.source === "clip") {
      fade(this.volume!, 0, 0.2)
      await sleep(0.22, signal)
    }
    await new Promise<void>((resolve) => {
      window.setTimeout(resolve, 3000)
      clip.addEventListener("seeked", () => resolve(), { once: true })
      clip.currentTime = to
    })
    signal.throwIfAborted()
    this.follower.reset()
    this.tunedAt = -1
    this.set({ source: "clip" })
    this.tick()
    fade(this.volume!, VOLUME, 0.25)
  }

  private tick = () => {
    const original = this.state.source === "original"
    const time = original ? audioContext().currentTime - this.zero : this.clip.currentTime
    this.set({ time: Math.max(0, Math.floor(time)) })
    const part = Math.floor(time / TEMPO_EVERY)
    if (original || part === this.tunedAt || !this.clip.duration) return
    this.tunedAt = part
    void clipTempo(this.file, time / this.clip.duration).then((bpm) => {
      if (this.tunedAt === part && this.state.source === "clip") this.set({ bpm })
    })
  }

  /** How far through a beat the sound is, 0 to 1, or null if that isn't clear. Call it once
   * a frame. */
  beat = (): number | null => {
    const { source, bpm } = this.state
    if (!source || !bpm) return null
    const context = audioContext()
    if (context.currentTime !== this.followed) {
      this.followed = context.currentTime
      this.follower.hear(audioSpectrum(), context.currentTime, bpm)
    }
    const { phase } = this.follower
    if (phase === null) return null
    // Speakers, wireless ones above all, play it a little later than it is read here.
    const late = phase - ((context.outputLatency || 0) * bpm) / 60
    return late - Math.floor(late)
  }
}
