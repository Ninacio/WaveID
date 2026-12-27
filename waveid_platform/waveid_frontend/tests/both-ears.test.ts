import assert from "node:assert/strict"
import { test } from "node:test"

import { bothEars, onlySide } from "../src/lib/both-ears.ts"

const sound = (...sides: number[][]) => {
  const channels = sides.map((side) => Float32Array.from(side))
  return { numberOfChannels: channels.length, getChannelData: (at: number) => channels[at] }
}
const heard = (made: ReturnType<typeof sound>) =>
  Array.from({ length: made.numberOfChannels }, (_, at) => [...made.getChannelData(at)])

test("a song on one side only is played on both", () => {
  assert.deepEqual(heard(bothEars(sound([0.5, -0.5], [0, 0.0001]))), [[0.5, -0.5], [0.5, -0.5]])
  assert.deepEqual(heard(bothEars(sound([0, 0], [0.25, 0.5]))), [[0.25, 0.5], [0.25, 0.5]])
})

test("a song with something on both sides is left alone", () => {
  assert.equal(onlySide(sound([0.5, 0.5], [0, 0.01])), null)
  assert.equal(onlySide(sound([0, 0], [0, 0])), null)
  assert.equal(onlySide(sound([0.5, 0.5])), null)
})
