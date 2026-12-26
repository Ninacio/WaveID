/** Finds how far two recordings of the same music are apart, by where their notes start.
 * That survives a change of pitch, level or sound quality. */

/** Seconds between readings. */
export const STEP = 0.0025
/** Readings each level is taken over. */
const SPAN = 4
/** The least the note starts must agree for the answer to count. Altered copies of a song
 * reached 0.58 or more, and 95% of other songs stayed below this. */
const AGREED = 0.45

/** The rise in level at each reading. `stretch` reads faster or slower. */
export function noteStarts(samples: Float32Array, rate: number, stretch = 1): Float32Array {
  const step = STEP * rate * stretch
  const readings = Math.max(0, Math.floor(samples.length / step) - SPAN)
  const out = new Float32Array(readings)
  let before = 0
  for (let r = 0; r < readings; r++) {
    const from = Math.floor(r * step)
    const to = Math.floor((r + SPAN) * step)
    let sum = 0
    // The change between samples, so that bass doesn't drown out the rest.
    for (let i = from + 1; i < to; i++) sum += (samples[i] - samples[i - 1]) ** 2
    const level = Math.log(sum / (to - from) + 1e-7)
    if (r) out[r] = Math.max(0, level - before)
    before = level
  }
  return out
}

/** Adds up evidence from several short pieces of what is heard. */
export class LineUp {
  private song: Float32Array
  private reach: number
  private fits: Float64Array
  private pieces = 0

  /** `reach` is the most the guess can be out, in seconds. `song` is read with the stretch
   * that makes it as fast as what is heard. */
  constructor(song: Float32Array, reach: number) {
    this.song = song
    this.reach = Math.round(reach / STEP)
    this.fits = new Float64Array(2 * this.reach + 1)
  }

  /** `guess` is where in the song the piece should start, in seconds as heard. */
  add(piece: Float32Array, guess: number) {
    const { song, reach } = this
    const at = Math.round(guess / STEP)
    this.pieces++
    for (let lag = -reach; lag <= reach; lag++) {
      const from = at + lag
      if (from < 0 || from + piece.length > song.length) continue
      let both = 0
      let a = 0
      let b = 0
      for (let i = 0; i < piece.length; i++) {
        both += piece[i] * song[from + i]
        a += piece[i] * piece[i]
        b += song[from + i] * song[from + i]
      }
      this.fits[lag + reach] += both / Math.sqrt(a * b + 1e-9)
    }
  }

  /** Seconds to add to the guesses, or null if the recordings don't clearly line up. */
  get late(): number | null {
    const { late, agreement } = this.best
    return agreement < AGREED ? null : late
  }

  /** The best few answers, in seconds: a loop fits in many places. */
  likely(count: number): number[] {
    const { fits, reach } = this
    const tops = Array.from(fits.keys()).filter((i) => {
      return fits[i] > 0 && fits[i] >= (fits[i - 1] ?? 0) && fits[i] > (fits[i + 1] ?? 0)
    })
    tops.sort((a, b) => fits[b] - fits[a])
    return tops.slice(0, count).map((i) => (i - reach) * STEP)
  }

  /** The best answer, and how well the note starts agree on it, 0 to 1. */
  get best(): { late: number; agreement: number } {
    let best = 0
    let where = 0
    this.fits.forEach((fit, i) => {
      // Music repeats, so of two good answers take the nearer.
      const value = fit * (1 - 0.15 * Math.abs(i / this.reach - 1))
      if (value > best) {
        best = value
        where = i
      }
    })
    return {
      late: (where - this.reach) * STEP,
      agreement: this.pieces ? this.fits[where] / this.pieces : 0,
    }
  }
}
