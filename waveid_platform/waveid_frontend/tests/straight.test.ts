import assert from "node:assert/strict"
import { test } from "node:test"

import { longestStraight } from "../src/lib/straight.ts"

const part = (query_start: number, query_end: number, ref_start: number, rate = 1) => ({
  query_start,
  query_end,
  ref_start,
  rate,
  fit: 0.5,
})

test("a song that runs on has no jump, even if its speed is bent", () => {
  assert.equal(longestStraight([]), null)
  assert.equal(longestStraight([part(0, 60, 5)]), null)
  assert.equal(longestStraight([part(0, 30, 5), part(24, 60, 29.3, 1.02)]), null)
})

test("of a phrase that starts over, the longest stretch without a jump is taken", () => {
  const held = [part(0, 10, 5), part(8, 14, 3), part(12, 26, 7), part(24, 32, 9)]
  assert.deepEqual(longestStraight(held), { from: 8, seconds: 18, start: 3, rate: 1 })
})
