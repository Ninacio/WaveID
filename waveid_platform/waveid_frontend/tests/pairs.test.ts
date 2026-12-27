import assert from "node:assert/strict"
import { test } from "node:test"

import type { MixSection } from "../src/lib/api.ts"
import { longest, mixWords, pairsIn, pairWith, rolesIn } from "../src/lib/pairs.ts"

const song = (id: string, from: number, to: number, label = "high") =>
  ({
    track_id: id,
    filename: `${id}.wav`,
    query_start: from,
    query_end: to,
    confidence_label: label,
  }) as MixSection

const layer = (beat: string | null, voice: string | null) => ({
  track_ids: ["a", "b"] as [string, string],
  query_start: 10,
  query_end: 40,
  beat,
  voice,
})

const called = (s: MixSection) => s.track_id.toUpperCase()
const ids = (sections: MixSection[]) => sections.map((s) => s.track_id)

test("two songs that play at once are a pair, in the order they come in", () => {
  const [pair, ...others] = pairsIn({ sections: [song("b", 10, 40), song("a", 0, 60)] })
  assert.deepEqual(ids(pair.songs), ["a", "b"])
  assert.deepEqual([pair.from, pair.to], [10, 40])
  assert.equal(others.length, 0)
})

test("songs that only change over aren't mixed together", () => {
  assert.deepEqual(pairsIn({ sections: [song("a", 0, 60), song("b", 52, 120)] }), [])
})

test("a song that only might be there isn't said to be mixed in", () => {
  assert.deepEqual(pairsIn({ sections: [song("a", 0, 60), song("b", 0, 60, "low")] }), [])
})

test("one song at two places isn't mixed with itself", () => {
  assert.deepEqual(pairsIn({ sections: [song("a", 0, 60), song("a", 20, 60)] }), [])
})

test("the mix is only described as far as it is known", () => {
  const sections = [song("a", 0, 60), song("b", 10, 40)]
  const words = (layers?: ReturnType<typeof layer>[]) =>
    mixWords(pairsIn({ sections, layers })[0], called)
  // Checks saved before there were layers have none.
  assert.equal(words(), "A and B play at the same time.")
  assert.equal(words([layer(null, null)]), "A and B play at the same time.")
  assert.equal(words([layer("a", null)]), "B over the beat of A.")
  assert.equal(words([layer("a", "b")]), "The vocals of B over the beat of A.")
  assert.equal(words([layer("b", "a")]), "The vocals of A over the beat of B.")
})

test("each song is labelled with what it gives", () => {
  const sections = [song("a", 0, 60), song("b", 10, 40)]
  assert.deepEqual(rolesIn(pairsIn({ sections, layers: [layer("b", "a")] })[0]), ["vocals", "beat"])
  assert.deepEqual(rolesIn(pairsIn({ sections, layers: [layer("a", null)] })[0]), ["beat", null])
})

test("a song in several mixes is shown in its longest", () => {
  const pairs = pairsIn({ sections: [song("a", 0, 60), song("b", 0, 20), song("c", 20, 60)] })
  assert.deepEqual(ids(longest(pairs)!.songs), ["a", "c"])
  assert.deepEqual(ids(pairWith("a", pairs, (other) => other === "b")!.songs), ["a", "b"])
  assert.equal(
    pairWith("b", pairs, (other) => other === "c"),
    null
  )
  assert.equal(longest([]), null)
})
