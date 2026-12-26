/** Changes the speed and pitch of a recording separately. */

/** Seconds of sound in each piece that is laid down when stretching. */
const PIECE = 0.06
/** How far to look for a piece that carries on smoothly, in seconds. */
const LOOK = 0.012
/** Samples either side that go into each new one when resampling. */
const TAPS = 12

/** Takes `length` samples from `from`, covering `ratio` times as much of the source, without
 * changing its pitch: overlapping pieces, each placed where it follows the last best. */
function stretch(
  source: Float32Array,
  from: number,
  length: number,
  ratio: number,
  rate: number
): Float32Array {
  const hop = Math.round((PIECE * rate) / 2)
  const look = Math.round(LOOK * rate)
  const out = new Float32Array(length + 2 * hop)
  const at = (i: number) => source[i] ?? 0
  let last = from - hop
  for (let to = -hop; to < length; to += hop) {
    const wanted = Math.round(from + to * ratio)
    // What came after the last piece in the source is what should come next.
    const next = last + hop
    let best = wanted
    let top = -Infinity
    for (let lag = -look; lag <= look && to > -hop; lag += 2) {
      let both = 0
      let power = 1e-9
      for (let i = 0; i < hop; i += 4) {
        const x = at(wanted + lag + i)
        both += x * at(next + i)
        power += x * x
      }
      const alike = both / Math.sqrt(power)
      if (alike > top) {
        top = alike
        best = wanted + lag
      }
    }
    for (let i = 0; i < 2 * hop; i++) {
      const place = to + i
      if (place >= 0) out[place] += at(best + i) * (0.5 - 0.5 * Math.cos((Math.PI * i) / hop))
    }
    last = best
  }
  return out
}

/** Reads `length` samples, `step` apart. Above 1 that raises the pitch. */
function resample(source: Float32Array, length: number, step: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(length)
  // What the new rate can't hold has to go first, or it comes back as other notes.
  const cutoff = Math.min(1, 1 / step)
  const reach = Math.ceil(TAPS / cutoff)
  for (let i = 0; i < length; i++) {
    const place = i * step
    const middle = Math.floor(place)
    let sum = 0
    for (let k = Math.max(0, middle - reach + 1); k <= middle + reach; k++) {
      const away = place - k
      const turn = Math.PI * away * cutoff
      const sinc = turn === 0 ? 1 : Math.sin(turn) / turn
      sum += (source[k] ?? 0) * sinc * (0.5 + 0.5 * Math.cos((Math.PI * away) / (reach + 1)))
    }
    out[i] = sum * cutoff
  }
  return out
}

/** `seconds` of a recording from `from`, played `speed` times as fast and `shift` semitones
 * higher. */
export function bend(
  source: Float32Array,
  rate: number,
  from: number,
  seconds: number,
  speed: number,
  shift: number
): Float32Array<ArrayBuffer> {
  const length = Math.round(seconds * rate)
  const start = Math.round(from * rate)
  if (speed === 1 && shift === 0) {
    const out = new Float32Array(length)
    out.set(source.subarray(start, start + length))
    return out
  }
  const pitch = 2 ** (shift / 12)
  const ratio = speed / pitch
  const longer = Math.ceil(length * pitch) + 2 * TAPS
  const stretched =
    Math.abs(ratio - 1) < 0.001
      ? source.subarray(start, start + longer)
      : stretch(source, start, longer, ratio, rate)
  return resample(stretched, length, pitch)
}
