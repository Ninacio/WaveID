import assert from "node:assert/strict"
import { test } from "node:test"

import type { MixSection } from "../src/lib/api.ts"
import { coverageNotes, coverageOf, shareText, totalText } from "../src/lib/coverage.ts"
import { readTracklist } from "../src/lib/read-songs.ts"

const song = (id: string, from: number, to: number, label = "high") =>
  ({ track_id: id, query_start: from, query_end: to, confidence_label: label }) as MixSection

const scan = (sections: MixSection[], duration = 100, heard = duration) => ({
  sections,
  query_duration: duration,
  heard,
  done: heard === duration,
})

const measured = (...args: Parameters<typeof scan>) => coverageOf(scan(...args))!
const shares = (of: ReturnType<typeof measured>) => of.songs.map((s) => s.percent)

test("songs that play at once each count in full, but only once in the total", () => {
  const of = measured([song("a", 2, 58), song("b", 12, 44, "medium"), song("c", 38, 62)], 62)
  assert.deepEqual(shares(of), [90, 52, 39])
  assert.deepEqual([of.identified, of.unidentified, of.overlaps], [97, 3, true])
})

test("songs one after another add up to the total", () => {
  const of = measured([song("a", 0, 40), song("b", 40, 70)])
  assert.deepEqual([shares(of), of.identified, of.unidentified], [[40, 30], 70, 30])
  assert.equal(of.overlaps, false)
})

test("a song at several places has one share, and none of it counts twice", () => {
  const of = measured([song("a", 0, 30), song("b", 30, 50), song("a", 20, 35), song("a", 60, 70)])
  assert.deepEqual(shares(of), [45, 20])
  assert.equal(of.identified, 60)
  assert.equal(shareText(of, "a"), "45% of the clip in all")
  assert.equal(shareText(of, "b"), "20% of the clip")
})

test("a song that may be chance has a share but isn't identified", () => {
  const of = measured([song("a", 0, 40), song("b", 50, 90, "low")])
  assert.deepEqual([shares(of), of.identified, of.unidentified], [[40, 40], 40, 60])
  assert.equal(of.overlaps, false)
  assert.match(coverageNotes(of).join(" "), /Low confidence/)
  const guess = measured([song("a", 0, 100, "low")])
  assert.deepEqual([guess.identified, guess.unidentified], [0, 100])
})

test("a scan that was stopped is measured as far as it got", () => {
  const of = measured([song("a", 0, 30)], 600, 60)
  assert.equal(shareText(of, "a"), "50% of the part checked")
  assert.equal(totalText(of), "Identified: 50% of the part checked. Unidentified: 50%.")
})

test("it is only all of the clip if nothing is left", () => {
  const nearly = measured([song("a", 0, 995)], 1000)
  assert.deepEqual([shares(nearly), nearly.identified, nearly.unidentified], [[99], 99, 1])
  const all = measured([song("a", 0, 100.4)], 100.6)
  assert.deepEqual([all.identified, all.unidentified, coverageNotes(all)], [100, 0, []])
})

test("a song that is hardly there isn't said to be nothing", () => {
  assert.equal(shareText(measured([song("a", 0, 10)], 7200), "a"), "under 1% of the clip")
})

test("without songs there is nothing to measure", () => {
  assert.equal(coverageOf(undefined), null)
  assert.equal(coverageOf(scan([])), null)
  assert.equal(coverageOf(scan([song("a", 0, 1)], 100, 0)), null)
})

test("shares under an exported tracklist aren't read as songs", () => {
  const list = "My set\n\n0:02 Someone - First\n0:38 Other - Second\n"
  const under = "\nShare of the clip:\nFirst - Remix 90%\nSecond 39%\n\nIdentified: 97% of the clip.\n"
  assert.deepEqual(readTracklist(list + under), readTracklist(list))
})
