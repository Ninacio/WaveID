import { audioContext, audioOutput, audioSpectrum } from "@/lib/audio"
import { BeatFollower } from "@/lib/beat"
import { clipTempo } from "@/lib/clip-tempo"
import { pageTurn } from "@/lib/breather"
import { loadClip, loadLanes } from "@/lib/compare-audio"
import {
  cross,
  cue,
  fade,
  lengthOf,
  load,
  makeChannel,
  makeDeck,
  placeDeck,
  setNow,
  sleep,
  swapBass,
  timeOf,
  unload,
  type Channel,
  type Deck,
} from "@/lib/deck"
import { noteStarts } from "@/lib/line-up"
import { stopPreview } from "@/lib/preview"
import { handover, pitchOf } from "@/lib/seam"
import { planSkip } from "@/lib/skip"
import { stretch } from "@/lib/stretch"

/** Plays a clip while it is being checked, and goes over to the original whenever a song is
 * found, then back. All that time the clip plays on unheard, and the original has the clip's
 * tempo, so the two are at the same moment of the music whenever one takes over. The last song
 * of a check plays on for a while instead. */

/** Where part of a clip lies in a catalogue track, all in seconds. */
export interface Place {
  /** The part of the clip. */
  from: number
  to: number
  /** The track's time at `from`. */
  start: number
  /** Track seconds per clip second. */
  rate: number
  /** How well the two fit there, at most 1. */
  fit: number
}

export interface Found {
  track_id: string
  /** A DJ may bend the tempo or jump about, so a song can lie in several. A song is found
   * before all of it has been heard, so ask again for more. */
  places: () => Place[]
  /** Whether that is all of them. */
  whole: () => boolean
  /** Whether the check is done. */
  checked: () => boolean
  /** Whether other songs are waiting to be heard. */
  waiting: () => boolean
  /** How much higher the clip sounds than the track. */
  semitones: number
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
const LEAD = 1.6
/** Seconds of the original. */
const ORIGINAL = 8
/** Seconds of the last song of a check, and to fade it out. It may run on past the clip. */
const OUTRO = 30
const OUTRO_FADE = 4
/** The least it plays on once the check is done. */
const AFTER = 14
/** With a check done within this many seconds, a song plays on until it is. */
const NEARLY = 20
/** Within this many seconds, either change may wait for a better moment. */
const CHOICE = 1.6
/** The least of the original that is worth going over for. */
const LEAST = 2
/** Seconds of a song that make room for all that, and how long to wait for them. */
const ENOUGH = 16
const PATIENCE = 10
/** Seconds of the clip and the track to load: the above, and time to load it in. */
const WINDOW = 26
/** The check hears far ahead. A song that begins within this many seconds is waited for;
 * the clip skips to any other. */
const SOON = 10
/** Seconds of a song that make room for the skip and all of the original. The skip begins
 * before a shorter one, by this much at most. */
const ROOM = 19
const EARLY = 6
/** Seconds to fade over: hardly any where the two are the same, a little more where one is a
 * remix of the other. */
const SEAM = 0.16
const REMIX_SEAM = 0.35
const FADE_OUT = 1.5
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

/** The place with the most of the song to hear, and the least else over it. */
function clearest(places: Place[]): Place | undefined {
  const worth = ({ from, to, fit }: Place) => Math.min(to - from, WINDOW) * Math.max(fit, 0.05)
  return [...places].sort((a, b) => worth(b) - worth(a))[0]
}

export class ListenAlong {
  state: Listening = { on: false, source: null, time: 0, bpm: undefined, failed: false }
  /** How far the check has listened, in seconds. */
  heard = 0

  private file: File
  /** The first is the one that is heard. */
  private players = [new Audio(), new Audio()]
  private decks: Deck[] = []
  private listeners = new Set<() => void>()
  private follower = new BeatFollower()
  private followed = 0
  private active = true
  private showing: { id: string; abort: AbortController; done: Promise<void> } | null = null
  /** The original's time, while it plays. */
  private toTrack: (() => number) | null = null
  /** Whether it is the last song, which plays on by itself. */
  private outro = false
  private began = performance.now()
  private clock = 0
  private halt = 0
  private tunedAt = -1

  constructor(file: File) {
    this.file = file
    for (const audio of this.players) {
      // Once through, it begins again.
      audio.addEventListener("ended", () => {
        const [deck] = this.decks
        if (deck?.audio !== audio || !this.state.on) return
        void load(deck, file, 0)
          .then(() => audio.play())
          .catch(() => undefined)
      })
    }
    this.players[0].addEventListener("error", () => {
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
    if (!this.decks.length) {
      this.decks = this.players.map(makeDeck)
      await load(this.decks[0], this.file, 0)
    }
    const [{ audio, volume }] = this.decks
    await this.catchUp().catch(() => undefined)
    if (!this.state.on) return
    try {
      await audio.play()
    } catch {
      if (this.state.on) this.set({ on: false })
      return
    }
    if (!this.state.on) return audio.pause()
    this.follower.reset()
    fade(volume, VOLUME, 0.6)
    this.set({ source: "clip" })
    window.clearInterval(this.clock)
    this.clock = window.setInterval(this.tick, 250)
    this.tick()
  }

  stop(seconds = 0.3) {
    this.showing?.abort.abort()
    this.showing = null
    window.clearInterval(this.clock)
    for (const { volume } of this.decks) fade(volume, 0, seconds)
    window.clearTimeout(this.halt)
    this.halt = window.setTimeout(
      () => this.decks.forEach(({ audio }) => audio.pause()),
      seconds * 1000 + 50
    )
    this.tunedAt = -1
    this.set({ on: false, source: null, bpm: undefined })
  }

  dispose() {
    this.stop(0.15)
    window.setTimeout(() => {
      for (const deck of this.decks) {
        unload(deck)
        deck.volume.disconnect()
        deck.ear.disconnect()
      }
    }, 300)
  }

  /** When there is nothing left to check, it falls quiet once the last song has been heard. */
  setActive(active: boolean) {
    this.active = active
    if (!active && !this.showing && this.state.on) this.stop(FADE_OUT)
  }

  /** Whether the check will be done within so many seconds, at the speed it has gone so far. */
  private doneWithin(seconds: number) {
    const pace = (this.heard / (performance.now() - this.began)) * 1000
    return pace > 0 && lengthOf(this.decks[0]) - this.heard < seconds * pace
  }

  /** Plays the original of a song that was found. Resolves when it has been heard, though
   * the last one plays on, or at once if nothing is playing. */
  reveal(found: Found): Promise<void> {
    if (!this.state.on) return Promise.resolve()
    if (this.showing?.id === found.track_id) return this.showing.done
    this.showing?.abort.abort()
    const abort = new AbortController()
    const done = new Promise<void>((heard) => {
      void this.show(found, abort.signal, heard)
        .catch(() => undefined)
        .then(() => {
          heard()
          if (this.showing?.abort !== abort) return
          this.showing = null
          if (!this.active) this.stop(FADE_OUT)
        })
    })
    this.showing = { id: found.track_id, abort, done }
    return done
  }

  /** Seconds until the clip gets to a time by playing on: from its end it begins again. */
  private until(time: number) {
    const [deck] = this.decks
    const wait = time - timeOf(deck)
    return wait < 0 ? wait + lengthOf(deck) : wait
  }

  private async show(found: Found, signal: AbortSignal, heard: () => void) {
    // A short clip can be named before its sound has begun.
    while (!this.state.source) {
      if (!this.state.on) return
      await sleep(0.1, signal)
    }
    const context = audioContext()
    const until = context.currentTime + PATIENCE
    while (
      !found.whole() &&
      context.currentTime < until &&
      !found.places().some((place) => place.to - place.from >= ENOUGH)
    ) {
      await sleep(0.2, signal)
    }
    const places = found.places()
    const clear = clearest(places)
    if (!clear) return
    // Already in the song, or nearly: play on. Otherwise go to where it is clearest, and hear
    // the clip's version first.
    const here = timeOf(this.decks[0])
    const left = Math.min(ENOUGH, 0.7 * (clear.to - clear.from))
    const inside = places.find(({ from, to }) => here >= from && here + left <= to)
    const near =
      inside ?? places.find(({ from, to }) => this.until(from) <= SOON && from + left <= to)
    const place = near ?? clear
    const room = Math.max(0, place.to - place.from - WINDOW)
    const from = inside ? here : near ? place.from : place.from + room / 2
    const part = {
      track_id: found.track_id,
      from,
      seconds: Math.min(WINDOW, place.to - from),
      start: place.start + (from - place.from) * place.rate,
      rate: place.rate,
      semitones: found.semitones,
    }
    const early = Math.min(EARLY, from, Math.max(0, ROOM - part.seconds))
    const skip = async (buffer: AudioBuffer) => {
      const longer = early && (await loadClip(this.file, from - early, part.seconds + early))
      signal.throwIfAborted()
      await this.skip(longer || buffer, from - early, signal)
    }
    let clip: AudioBuffer | undefined
    let clipStarts: Float32Array = new Float32Array()
    let moved: Promise<void> | undefined
    const late = found.checked() || this.doneWithin(2 * NEARLY)
    const onClip = ({ buffer }: { buffer: AudioBuffer }) => {
      clip = buffer
      clipStarts = noteStarts(buffer.getChannelData(0), buffer.sampleRate)
      // The clip's version can be heard while the original is put in step with it.
      if (!near) moved = skip(buffer)
      moved?.catch(() => undefined)
    }
    // With a little over, for the time it takes to load.
    const more = late ? Math.max(0, OUTRO + 10 - part.seconds) : 0
    const matched = await loadLanes(this.file, part, signal, onClip, more)
    await moved
    signal.throwIfAborted()
    if (!clip) return
    const { sure, rate, start, level } = matched
    const track = matched.lane.buffer
    const pitch = await pitchOf(clip, track, rate, found.semitones)
    // Playing it faster also makes it higher; the rest of the tempo has to leave the key alone.
    const slower = rate / pitch
    const { onward } = matched
    const original = Math.abs(slower - 1) < 2e-4 ? onward : await stretch(context, onward, slower)
    await pageTurn()
    const trackStarts = noteStarts(track.getChannelData(0), track.sampleRate, rate)

    // Very short clips have to make do with less of everything.
    const lead = near && !inside ? Math.min(LEAD, clip.duration / 10) : 0.4
    const choice = Math.min(CHOICE, clip.duration / 8)
    const least = Math.min(LEAST, clip.duration / 4)
    // It may have run on too far, or begun again, while the original was loading.
    const latest = from + clip.duration - 1 - lead - choice - least
    if (latest < from + 0.3) return
    const missed = () => timeOf(this.decks[0]) > latest
    if (missed() && this.until(from) <= SOON) {
      while (missed()) await sleep(0.1, signal)
    } else if (missed() || timeOf(this.decks[0]) < from - SOON - 1) {
      await skip(clip)
    }
    const deck = this.decks[0]
    /** Seconds into the loaded part of the clip, for a time of the context. */
    const ahead = await placeDeck(deck, clip, from, signal)
    const now = context.currentTime + ahead
    const end = clip.duration - SEAM
    const enter = handover(clipStarts, trackStarts, now + lead, Math.min(now + lead + choice, end))
    const leave = handover(
      clipStarts,
      trackStarts,
      Math.min(enter + ORIGINAL - choice / 2, end - 0.5),
      Math.min(enter + ORIGINAL + choice / 2, end)
    )
    if (leave - enter < least) return

    const seam = sure ? SEAM : REMIX_SEAM
    // Done just as the note begins.
    const over = Math.max(context.currentTime + 0.05, enter - ahead - seam)
    const back = leave - ahead - seam
    const source = context.createBufferSource()
    const gain = context.createGain()
    gain.gain.value = 0
    source.buffer = original
    source.playbackRate.value = pitch
    source.connect(gain).connect(audioOutput())
    source.start(over, Math.max(0, (over + ahead) * pitch))
    cross(deck.volume, gain, VOLUME * level, over, seam, sure)
    /** When it is back with the clip, by the audio clock. */
    let returnedAt = 0
    try {
      await sleep(over + seam / 2 - context.currentTime, signal)
      this.toTrack = () => start + (context.currentTime + ahead) * rate
      this.set({ source: "original" })
      this.tick()
      await sleep(back - 0.15 - context.currentTime, signal)
      const until = onward.duration / rate - ahead - OUTRO_FADE
      const holds = !found.checked() && this.doneWithin(NEARLY)
      while (
        holds &&
        !found.checked() &&
        !found.waiting() &&
        context.currentTime < until - 0.5
      ) {
        await sleep(0.2, signal)
      }
      if (found.checked() && !found.waiting()) {
        // With nothing left to check, the original is what it ends on.
        this.outro = true
        heard()
        const end = Math.max(enter + OUTRO - ahead, context.currentTime + AFTER) - OUTRO_FADE
        await sleep(Math.min(end, until) - context.currentTime, signal)
      } else {
        // Held for longer, it has missed the note that would have hidden the change.
        const held = context.currentTime > back
        const change = held ? 1.5 : seam
        returnedAt = Math.max(context.currentTime, back)
        cross(gain, deck.volume, VOLUME, returnedAt, change, sure && !held)
        returnedAt += change
        await sleep(returnedAt - change / 2 - context.currentTime, signal)
      }
    } finally {
      this.toTrack = null
      this.outro = false
      // Another song was found meanwhile, or another check has begun.
      const goOn = this.state.on && !returnedAt && (signal.aborted || this.active)
      if (returnedAt) {
        source.stop(returnedAt + 0.05)
      } else {
        const seconds = signal.aborted ? 0.3 : OUTRO_FADE
        fade(gain, 0, seconds)
        source.stop(context.currentTime + seconds + 0.05)
        if (goOn) fade(deck.volume, VOLUME, seconds)
      }
      if (this.state.on && (returnedAt || goOn)) {
        this.set({ source: "clip" })
        this.tick()
      }
    }
  }

  /** Goes over to another part of the clip. That part is played from memory first, where it
   * can start on the beat and at the tempo of the old one. Once it has its own tempo again,
   * the other deck takes over, which has got into step unheard. */
  private async skip(clip: AudioBuffer, from: number, signal: AbortSignal) {
    const [old, next] = this.decks
    const context = audioContext()
    next.audio.pause()
    const plan = await planSkip(this.file, old, clip, signal)
    const { at, seconds } = plan
    const between: Channel = makeChannel()
    const sources = [
      { buffer: plan.eased, when: at, offset: 0 },
      {
        buffer: clip,
        when: plan.eased ? at + plan.easedBy : at,
        offset: plan.eased ? plan.after : plan.start,
      },
    ].flatMap(({ buffer, when, offset }) => {
      if (!buffer) return []
      const source = context.createBufferSource()
      source.buffer = buffer
      source.connect(between.bass)
      source.start(when, offset)
      return source
    })
    cross(old.volume, between.volume, VOLUME, at, seconds, false)
    swapBass(old, between, at + plan.bass, plan.turn)
    let swapped = false
    try {
      const ready = cue(next, this.file, clip, from, plan.after - at - plan.easedBy, signal)
      ready.catch(() => undefined)
      await sleep(at + seconds / 2 - context.currentTime, signal)
      this.decks = [next, old]
      swapped = true
      this.follower.reset()
      this.tunedAt = -1
      this.tick()
      await sleep(at + seconds + 0.05 - context.currentTime, signal)
      old.audio.pause()
      setNow(old.bass.gain, 0)
      await ready
      const over = Math.max(at + plan.easedBy, context.currentTime) + 0.05
      cross(between.volume, next.volume, VOLUME, over, SEAM, true)
      await sleep(over + SEAM - context.currentTime, signal)
    } catch (error) {
      // Another song was found meanwhile, or the sound was turned off.
      fade(between.volume, 0, 0.3)
      setNow(old.bass.gain, 0)
      if (this.state.on) fade((swapped ? next : old).volume, VOLUME, 0.3)
      if (swapped && this.state.on) fade(old.volume, 0, 0.3)
      if (!swapped) next.audio.pause()
      throw error
    } finally {
      for (const source of sources) source.stop(context.currentTime + 0.5)
      window.setTimeout(() => between.volume.disconnect(), 1000)
    }
  }

  private async catchUp() {
    const [deck] = this.decks
    const last = lengthOf(deck) || Infinity
    if (this.heard > timeOf(deck) + 20 && this.heard < last - 5) {
      await load(deck, this.file, this.heard)
    }
  }

  private tick = () => {
    const currentTime = timeOf(this.decks[0])
    const duration = lengthOf(this.decks[0])
    const time = this.toTrack ? this.toTrack() : currentTime
    this.set({ time: Math.max(0, Math.floor(time)) })
    // Unheard, the clip may have begun again.
    if (this.outro) return
    // The original has the clip's tempo, so it goes for both.
    const part = Math.floor(currentTime / TEMPO_EVERY)
    if (part === this.tunedAt || !duration) return
    this.tunedAt = part
    void clipTempo(this.file, currentTime / duration).then((bpm) => {
      if (this.tunedAt === part && this.state.on) this.set({ bpm })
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
