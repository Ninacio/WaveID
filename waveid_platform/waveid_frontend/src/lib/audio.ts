/** One audio context and one output for the whole app, so the plates can move to
 * whatever is playing. */

let context: AudioContext | null = null
let analyser: AnalyserNode | null = null
let samples: Float32Array<ArrayBuffer> | null = null
let spectrum = new Uint8Array(0)

export function audioContext(): AudioContext {
  context ??= new AudioContext()
  return context
}

/** Connect players here instead of to the speakers. */
export function audioOutput(): AudioNode {
  if (!analyser) {
    analyser = audioContext().createAnalyser()
    analyser.fftSize = 1024
    analyser.smoothingTimeConstant = 0
    samples = new Float32Array(analyser.fftSize)
    analyser.connect(audioContext().destination)
  }
  return analyser
}

/** How loud each frequency is right now, 0 to 255, from low to high. */
export function audioSpectrum(): Uint8Array {
  if (!analyser) return spectrum
  if (!spectrum.length) spectrum = new Uint8Array(analyser.frequencyBinCount)
  analyser.getByteFrequencyData(spectrum)
  return spectrum
}

let level = 0
let readAt = 0

/** How loud the app is right now, 0 to 1. */
export function audioLevel(): number {
  if (!analyser || !samples) return 0
  const now = performance.now()
  if (now - readAt < 8) return level
  readAt = now
  analyser.getFloatTimeDomainData(samples)
  let sum = 0
  for (const sample of samples) sum += sample * sample
  level = Math.min(1, Math.sqrt(sum / samples.length) * 2.6)
  return level
}
