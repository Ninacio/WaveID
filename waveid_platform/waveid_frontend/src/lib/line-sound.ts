/** How far each line of a cut headline is off its place. */

/** From the lowest line to the highest, in hertz. */
const LOW = 50
const HIGH = 8000
/** A struck headline takes about a second to come to rest. */
const REST = 4.2
/** In ems. Any further and a narrow name is hard to read. */
const FURTHEST = 0.1

export class LineSound {
  /** How loud each line's part of the sound is now, and has been lately. */
  private now: Float32Array
  private lately: Float32Array
  private time = 0
  private struck = -Infinity

  private count: number

  constructor(count: number) {
    this.count = count
    this.now = new Float32Array(count)
    this.lately = new Float32Array(count)
  }

  /** Sets it swinging once, like a string. */
  strike() {
    this.struck = this.time
  }

  /** Moves on by `seconds`. `spectrum` runs from 0 to 255 over every frequency up to `top`,
   * or is null in silence. Says whether anything still moves. */
  step(seconds: number, spectrum: Uint8Array | null, top: number): boolean {
    this.time += seconds
    let loudest = 0
    for (let line = 0; line < this.count; line++) {
      let heard = 0
      if (spectrum?.length) {
        const share = 1 - line / Math.max(1, this.count - 1)
        const pitch = LOW * (HIGH / LOW) ** share
        const bin = Math.min(spectrum.length - 1, Math.round((pitch / top) * spectrum.length))
        heard = Math.max(0, (spectrum[bin] - 70) / 185)
      }
      // Quick to jump, slower to fall back.
      const rate = heard > this.now[line] ? 28 : 7
      this.now[line] += (heard - this.now[line]) * (1 - Math.exp(-rate * seconds))
      this.lately[line] += (heard - this.lately[line]) * (1 - Math.exp(-1.6 * seconds))
      loudest = Math.max(loudest, this.now[line])
    }
    return loudest > 0.015 || this.swing() > 0.004
  }

  private swing(): number {
    const since = this.time - this.struck
    return since < 5 ? (1 - Math.exp(-30 * since)) * Math.exp(-REST * since) : 0
  }

  /** In ems, to the right of its place. */
  offset(line: number): number {
    // Music is loud nearly all the time, so what counts is how it stands out.
    const hit = Math.max(0, this.now[line] - this.lately[line])
    const loud = 0.03 * this.now[line] + 0.26 * hit
    const sound = Math.min(FURTHEST, loud) * Math.sin(line * 0.62 + this.time * 2.4)
    const since = this.time - this.struck
    return sound + (since < 5 ? 0.2 * this.swing() * Math.sin(line * 0.75 - since * 13) : 0)
  }

  /** The share of its height that a line gives up, which leaves a gap to the next. */
  gap(line: number): number {
    return Math.min(0.3, 0.14 * this.now[line] + 1.6 * Math.abs(this.offset(line)))
  }
}
