/** Evens out two recordings of a song, as a track is often mastered louder than the set it
 * is played in. */

/** The most a recording is turned down or up. Up can clip, so there is less room. */
const LEAST = 0.2
const MOST = 1.25

/** All channels as one, from `from` for `seconds`. */
export function mono(
  buffer: AudioBuffer,
  from = 0,
  seconds = buffer.duration
): Float32Array<ArrayBuffer> {
  const begin = Math.max(0, Math.round(from * buffer.sampleRate))
  const end = Math.min(buffer.length, begin + Math.round(seconds * buffer.sampleRate))
  const out = new Float32Array(Math.max(0, end - begin))
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const data = buffer.getChannelData(channel)
    for (let i = 0; i < out.length; i++) out[i] += data[begin + i] / buffer.numberOfChannels
  }
  return out
}

type Filter = [b0: number, b1: number, b2: number, a1: number, a2: number]

/** The two filters of ITU-R BS.1770, which weigh sound roughly as ears do. */
function weighting(rate: number): Filter[] {
  const shelf = (): Filter => {
    const k = Math.tan((Math.PI * 1681.974450955533) / rate)
    const q = 0.7071752369554196
    const high = 10 ** (3.999843853973347 / 20)
    const band = high ** 0.4996667741545416
    const a0 = 1 + k / q + k * k
    return [
      (high + (band * k) / q + k * k) / a0,
      (2 * (k * k - high)) / a0,
      (high - (band * k) / q + k * k) / a0,
      (2 * (k * k - 1)) / a0,
      (1 - k / q + k * k) / a0,
    ]
  }
  const highPass = (): Filter => {
    const k = Math.tan((Math.PI * 38.13547087602444) / rate)
    const q = 0.5003270373238773
    const a0 = 1 + k / q + k * k
    return [1, -2, 1, (2 * (k * k - 1)) / a0, (1 - k / q + k * k) / a0]
  }
  return [shelf(), highPass()]
}

/** How loud a recording sounds, in proportion to its samples. */
export function loudness(samples: Float32Array, rate: number): number {
  const [[b0, b1, b2, a1, a2], [, , , c1, c2]] = weighting(rate)
  let x1 = 0
  let x2 = 0
  let y1 = 0
  let y2 = 0
  let z1 = 0
  let z2 = 0
  let sum = 0
  for (const x of samples) {
    const y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
    const z = y - 2 * y1 + y2 - c1 * z1 - c2 * z2
    x2 = x1
    x1 = x
    y2 = y1
    y1 = y
    z2 = z1
    z1 = z
    sum += z * z
  }
  return Math.sqrt(sum / Math.max(1, samples.length))
}

/** The same for its loudest second, so that a quiet start doesn't hide a loud part. */
export function loudestSecond(samples: Float32Array, rate: number): number {
  let loudest = 0
  for (let at = 0; at === 0 || at + rate <= samples.length; at += Math.round(rate / 2)) {
    loudest = Math.max(loudest, loudness(samples.subarray(at, at + rate), rate))
  }
  return loudest
}

/** What to multiply a recording by so that it sounds as loud as another. */
export function evenOut(loud: number, target: number): number {
  if (loud < 1e-4 || target < 1e-4) return 1
  return Math.min(MOST, Math.max(LEAST, target / loud))
}
