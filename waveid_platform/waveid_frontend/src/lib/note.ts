import { audioContext, audioOutput } from "@/lib/audio"

/** A soft note to hear the volume by. */

const PARTIALS = [
  [220, 1],
  [330, 0.45],
  [440, 0.35],
  [880, 0.08],
]
const LASTS = 0.9
/** Dragging asks for far more notes than anyone wants to hear, in milliseconds. */
const APART = 140

let last = 0
let before: GainNode | null = null

/** Call it from a press, or the browser may refuse to make a sound. */
export async function playNote() {
  const now = performance.now()
  if (now - last < APART) return
  last = now
  const context = audioContext()
  const runs = () => context.state === "running"
  if (!runs()) {
    await Promise.race([context.resume(), new Promise((go) => window.setTimeout(go, 800))])
    if (!runs()) return
  }
  const at = context.currentTime
  // One note at a time, or a long drag would pile them up.
  before?.gain.setTargetAtTime(0, at, 0.03)
  const damper = context.createGain()
  before = damper
  const shape = context.createGain()
  shape.gain.setValueAtTime(0, at)
  shape.gain.linearRampToValueAtTime(0.28, at + 0.015)
  shape.gain.exponentialRampToValueAtTime(0.0005, at + LASTS)
  shape.connect(damper).connect(audioOutput())
  PARTIALS.forEach(([pitch, share], i) => {
    const tone = context.createOscillator()
    const loud = context.createGain()
    tone.frequency.value = pitch
    loud.gain.value = share
    tone.connect(loud).connect(shape)
    tone.start(at)
    tone.stop(at + LASTS)
    if (i === 0) tone.onended = () => damper.disconnect()
  })
}
