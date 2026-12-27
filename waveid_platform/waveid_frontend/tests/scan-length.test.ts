import assert from "node:assert/strict"
import { test } from "node:test"

import { needsScan } from "../src/lib/scan-length.ts"

test("a long clip is scanned whatever it sounds like as a whole", () => {
  assert.equal(needsScan(20, "high"), true)
  assert.equal(needsScan(3600, "low"), true)
})

test("a short clip is only scanned without a sure answer", () => {
  assert.equal(needsScan(10, "low"), true)
  assert.equal(needsScan(10, "medium"), true)
  assert.equal(needsScan(10, "high"), false)
  assert.equal(needsScan(10, undefined), false)
})

test("too little to go by isn't scanned", () => {
  assert.equal(needsScan(7, "low"), false)
  assert.equal(needsScan(0, undefined), false)
})
