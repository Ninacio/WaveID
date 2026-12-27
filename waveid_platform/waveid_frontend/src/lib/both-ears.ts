/** Some files hold sound on one side only, often from a bad conversion. Played as they are,
 * they are heard in one ear. */

/** Below this a side is silent; an MP3 leaves a trace even of silence. */
const SILENT = 0.0005

interface Sound {
  numberOfChannels: number
  getChannelData: (channel: number) => Float32Array
}

const quiet = (side: Float32Array) => {
  for (const sample of side) if (sample > SILENT || sample < -SILENT) return false
  return true
}

/** The side that holds all the sound, 0 or 1, or null if both do or neither. */
export function onlySide(sound: Sound): 0 | 1 | null {
  if (sound.numberOfChannels !== 2) return null
  const [left, right] = [quiet(sound.getChannelData(0)), quiet(sound.getChannelData(1))]
  return left === right ? null : left ? 1 : 0
}

/** `sound`, with a silent side filled from the other. */
export function bothEars<T extends Sound>(sound: T): T {
  const side = onlySide(sound)
  if (side !== null) sound.getChannelData(1 - side).set(sound.getChannelData(side))
  return sound
}
