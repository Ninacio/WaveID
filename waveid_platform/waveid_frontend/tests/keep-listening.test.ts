import assert from "node:assert/strict"
import { test } from "node:test"

import { CHECK_EVERY, checkDue, FIRST_CHECK, SONG_SECONDS } from "../src/lib/keep-listening.ts"

test("the first check waits until there is enough to go by", () => {
  assert.equal(checkDue(0, 0), false)
  assert.equal(checkDue(FIRST_CHECK - 0.1, 0), false)
  assert.equal(checkDue(FIRST_CHECK, 0), true)
})

test("later checks keep their distance, however long one took", () => {
  assert.equal(checkDue(FIRST_CHECK + CHECK_EVERY - 0.1, FIRST_CHECK), false)
  assert.equal(checkDue(FIRST_CHECK + CHECK_EVERY, FIRST_CHECK), true)
  assert.equal(checkDue(40, 20), true)
})

test("a song gets several checks before it ends", () => {
  let last = 0
  let checks = 0
  for (let now = 0; now < SONG_SECONDS; now += 0.2) {
    if (!checkDue(now, last)) continue
    last = now
    checks++
  }
  assert.ok(checks >= 8)
})
