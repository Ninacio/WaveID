/** Finds where the beats fall in sound as it plays, given how fast they come. */

const BANDS = 24
/** Seconds of music it goes by. Longer is steadier, shorter recovers sooner. */
const MEMORY = 8
/** The least the starts of notes must agree on where the beat is. */
const AGREED = 0.1
/** How much each finer division of the beat counts: together they make a sharp pulse. */
const WEIGHTS = [1, 0.6, 0.36]
const PLACES = 48
/** Seconds to ignore after a jump: sound fading in is not a note. */
const DEAF = 0.7
/** Seconds of music it needs before it says where the beat is. */
const SURE = 2

export class BeatFollower {
  private before = new Float32Array(BANDS)
  private last = 0
  /** Seconds since it began or the sound jumped. */
  private since = 0
  private usual = 0
  /** Beats since it began, counted from an arbitrary point. */
  private count = 0
  // Note starts summed as arrows, one full turn to a beat (then to a half and a third):
  // they add up where they agree.
  private east = new Float64Array(WEIGHTS.length)
  private north = new Float64Array(WEIGHTS.length)
  private total = 0
  /** Where in the count the beat falls, 0 to 1. */
  private place: number | null = null

  /** The sound has jumped: forget where the beats were. */
  reset() {
    this.east.fill(0)
    this.north.fill(0)
    this.total = 0
    this.last = 0
    this.since = 0
    this.place = null
  }

  /** Takes in one moment. `spectrum` is a loudness from 0 to 255 for each frequency, evenly
   * spaced; `now` is in seconds. */
  hear(spectrum: Uint8Array, now: number, bpm: number) {
    const passed = this.last ? now - this.last : 0
    this.last = now
    let rise = 0
    for (let b = 0, from = 1; b < BANDS; b++) {
      const edge = 1 + (spectrum.length - 1) * ((40 ** ((b + 1) / BANDS) - 1) / 39)
      const to = Math.max(from + 1, Math.round(edge))
      let sum = 0
      for (let i = from; i < to; i++) sum += spectrum[i]
      const level = sum / (to - from)
      rise += Math.max(0, level - this.before[b])
      this.before[b] = level
      from = to
    }
    // Skip the first moment, and any gap in which the page was asleep.
    if (passed <= 0) return
    this.count += (passed * bpm) / 60
    if (passed > 0.25) return
    const start = Math.max(0, rise - 1.2 * this.usual)
    this.usual += (rise - this.usual) * (1 - Math.exp(-passed / 0.5))
    this.since += passed
    if (this.since < DEAF) return
    const fade = Math.exp(-passed / MEMORY)
    this.total = this.total * fade + start
    for (let h = 0; h < WEIGHTS.length; h++) {
      const angle = 2 * Math.PI * (h + 1) * this.count
      this.east[h] = this.east[h] * fade + start * Math.cos(angle)
      this.north[h] = this.north[h] * fade + start * Math.sin(angle)
    }
    this.settle()
  }

  private settle() {
    let best = 0
    let place = 0
    for (let k = 0; k < PLACES; k++) {
      let fit = 0
      for (let h = 0; h < WEIGHTS.length; h++) {
        const angle = (2 * Math.PI * (h + 1) * k) / PLACES
        fit += WEIGHTS[h] * (this.east[h] * Math.cos(angle) + this.north[h] * Math.sin(angle))
      }
      if (fit > best) {
        best = fit
        place = k / PLACES
      }
    }
    const sure = this.since > DEAF + SURE && this.total > 0
    this.place = sure && best / this.total > AGREED ? place : null
  }

  /** How far through a beat the sound is, 0 to 1; null while that isn't clear. */
  get phase(): number | null {
    if (this.place === null) return null
    const phase = this.count - this.place
    return phase - Math.floor(phase)
  }
}
