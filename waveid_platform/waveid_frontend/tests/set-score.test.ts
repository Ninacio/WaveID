import assert from "node:assert/strict"
import { test } from "node:test"

import { readResults, readTracklist } from "../src/lib/read-songs.ts"
import { judge, rowsFor, sameSong, sum, tally, UNSURE, WRONG } from "../src/lib/set-score.ts"
import type { NamedSong } from "../src/lib/set-score.ts"

const read = (text: string) =>
  readTracklist(text).songs.map((s) => [s.artist, s.title, s.times[0] ?? null])
const name = (artist: string, title: string, ...spans: [number, number][]): NamedSong => ({
  key: `${artist}/${title}`,
  artist,
  title,
  spans,
})

test("reads the usual ways to write a tracklist", () => {
  const want = [
    ["Amerie", "1 Thing", 0],
    ["(G)I-DLE", "TOMBOY", 215],
    ["Beyoncé", "Déjà Vu (feat. JAY-Z)", 3725],
  ]
  const styles = [
    "0:00 Amerie - 1 Thing\n3:35 (G)I-DLE - TOMBOY\n1:02:05 Beyoncé - Déjà Vu (feat. JAY-Z)",
    "1. [00:00] Amerie – 1 Thing\n2. [03:35] (G)I-DLE – TOMBOY\n3. [62:05] Beyoncé – Déjà Vu (feat. JAY-Z)",
    "00:00:00 - Amerie - 1 Thing\r\n00:03:35 - (G)I-DLE - TOMBOY\r\n01:02:05 - Beyoncé - Déjà Vu (feat. JAY-Z)",
    "My Set, Vol 2\nTracklist:\n(0:00) 01. Amerie - 1 Thing\n(3:35) 02. (G)I-DLE - TOMBOY\n(1:02:05) 03. Beyoncé - Déjà Vu (feat. JAY-Z)\nhttps://example.com",
    "0:00 - 3:35 Amerie - 1 Thing\n3:35 - 62:05 (G)I-DLE - TOMBOY\n62:05 - 66:00 Beyoncé - Déjà Vu (feat. JAY-Z)",
    "Amerie - 1 Thing 0:00\n(G)I-DLE - TOMBOY [3:35]\nBeyoncé - Déjà Vu (feat. JAY-Z) - 1:02:05",
  ]
  for (const style of styles) assert.deepEqual(read(style), want, style)
})

test("reads lists without times, and keeps numbers that belong to a name", () => {
  assert.deepEqual(read("Tracklist\n01 - 50 Cent - 21 Questions\n02 - 112 - Peaches & Cream"), [
    ["50 Cent", "21 Questions", null],
    ["112", "Peaches & Cream", null],
  ])
  assert.deepEqual(read("21 Savage - a lot\n1 Thing by Amerie\nJAY-Z - 4:44"), [
    ["21 Savage", "a lot", null],
    ["JAY-Z", "4:44", null],
  ])
  assert.deepEqual(read("1 Thing\nHalfcrazy"), [
    ["", "1 Thing", null],
    ["", "Halfcrazy", null],
  ])
})

test("what is mixed in takes the time of the song under it, and an ID has no name", () => {
  const { songs, skipped } = readTracklist(
    "Live at home\n0:00 A - One\nw/ B - Two\n4:00 ID - ID\n8:00 ID\n9:00 C - Three\n12:00 A - One"
  )
  assert.deepEqual(
    songs.map((s) => [s.label, s.times, s.unnamed]),
    [
      ["A - One", [0, 720], false],
      ["B - Two", [0], false],
      ["ID - ID", [240], true],
      ["ID", [480], true],
      ["C - Three", [540], false],
    ]
  )
  assert.deepEqual(skipped, ["Live at home"])
})

test("reads a service's raw reply, its spreadsheet or a plain list alike", () => {
  const reply = JSON.stringify({
    status: "success",
    result: [
      {
        songs: [
          {
            score: 100,
            artist: "Amerie",
            title: "1 Thing",
            timecode: "02:11",
            start_offset: 1500,
            spotify: { title: "Not this", artist: "Nobody" },
          },
        ],
        offset: "00:00:12",
      },
      { songs: [{ artist: "Amerie", title: "1 Thing", timecode: "02:23" }], offset: "00:24" },
      { songs: [], offset: "00:36" },
    ],
  })
  const [song, ...others] = readResults(reply).songs
  assert.deepEqual([song.label, song.times, others], ["Amerie - 1 Thing", [13.5, 24], []])

  const artists = {
    metadata: { music: [{ title: "Do It", artists: [{ name: "A" }, { name: "B" }] }] },
  }
  assert.equal(readResults(JSON.stringify(artists)).songs[0].label, "A, B - Do It")

  const sheet =
    'offset,artist,title\n00:12,"Earth, Wind & Fire","Say ""Yes"""\n00:24,Amerie,1 Thing\n'
  assert.deepEqual(
    readResults(sheet).songs.map((s) => [s.artist, s.title, s.times]),
    [
      ["Earth, Wind & Fire", 'Say "Yes"', [12]],
      ["Amerie", "1 Thing", [24]],
    ]
  )
  assert.deepEqual(
    readResults("[0:00] Amerie - 1 Thing\n[3:00] Unknown").songs.map((s) => s.label),
    ["Amerie - 1 Thing"]
  )
})

test("the same song, however it is written", () => {
  const same: [string, string, string, string, string | null][] = [
    ["Beyoncé", "Déjà Vu (feat. JAY-Z)", "Beyonce", "Deja Vu", null],
    ["(G)I-DLE", "TOMBOY", "GI-DLE", "Tomboy", null],
    ["The Weeknd", "Blinding Lights", "Weeknd", "Blinding Lights (Official Video)", null],
    ["Missy Elliott", "Work It", "Missy Elliot", "Work It [Explicit]", null],
    ["Drake feat. Wizkid & Kyla", "One Dance", "Wizkid", "One Dance", null],
    ["Fred again..", "Marea (We've Lost Dancing)", "Fred Again", "Marea - Radio Edit", null],
    ["Amerie", "1 Thing (Sefa Remix)", "Amerie", "1 Thing", "version"],
    ["Amerie", "1 Thing", "", "Amerie - 1 Thing", null],
    ["Amerie", "1 Thing", "", "1 Thing", "no-artist"],
    ["", "1 Thing by Amerie", "Amerie", "1 Thing", null],
    ["1 Thing", "Amerie", "Amerie", "1 Thing", null],
    ["AOA", "흔들려 (Excuse Me)", "AOA", "Excuse Me", null],
    ["Kendrick Lamar", "LOVE. (feat. Zacari)", "LOVE ft. Zacari", "Kendrick Lamar", null],
  ]
  for (const [a, b, c, d, note] of same) {
    const found = sameSong({ artist: a, title: b }, { artist: c, title: d })
    assert.deepEqual(found, { note }, `${a} - ${b} / ${c} - ${d}`)
  }
})

test("different songs stay different", () => {
  const apart: [string, string, string, string][] = [
    ["Rihanna", "Stay", "The Kid LAROI", "Stay"],
    ["Rihanna", "Stay", "Rihanna", "Umbrella"],
    ["Artist", "Interlude 1", "Artist", "Interlude 2"],
    ["Usher", "Yeah!", "", "Yeah Yeah Yeahs by Someone"],
    ["Amerie", "1 Thing", "", "Thing"],
    ["Amerie", "1 Thing (Official Video)", "Amerie", "Touch (Official Video)"],
  ]
  for (const [a, b, c, d] of apart) {
    const found = sameSong({ artist: a, title: b }, { artist: c, title: d })
    assert.equal(found, null, `${a} - ${b} / ${c} - ${d}`)
  }
})

test("a right name at the wrong time doesn't count", () => {
  const { songs } = readTracklist("0:00 A - One\n5:00 B - Two\n40:00 C - Three")
  const [early, late] = judge(
    songs,
    [name("B", "Two", [280, 420]), name("C", "Three", [60, 120])],
    {}
  )
  assert.equal(early.song?.title, "Two")
  assert.equal(late.song, null)
  assert.equal(late.elsewhere?.title, "Three")
  // Found where it belongs as well.
  const [both] = judge(songs, [name("C", "Three", [60, 120], [2500, 2600])], {})
  assert.equal(both.song?.title, "Three")
})

test("a name is only let off within the place that has none", () => {
  const { songs } = readTracklist("0:00 A - One\n5:00 ID - ID\n10:00 C - Three")
  const judged = judge(
    songs,
    [name("X", "Inside", [400, 440]), name("Y", "Just after", [620, 660])],
    {}
  )
  assert.deepEqual(
    judged.map((j) => j.unsure),
    [true, false]
  )
})

test("choices made by hand win, until the song they name is gone", () => {
  const { songs } = readTracklist("A - One\nB - Two")
  const odd = name("", "track 07 final")
  const pick = (choice: string) => judge(songs, [odd], { [odd.key]: choice })[0]
  assert.equal(judge(songs, [odd], {})[0].song, null)
  assert.equal(pick(songs[1].key).song?.title, "Two")
  assert.equal(pick(UNSURE).unsure, true)
  assert.equal(judge(songs, [name("A", "One")], { "A/One": WRONG })[0].song, null)
  assert.equal(judge(songs, [name("A", "One")], { "A/One": "gone|gone" })[0].song?.title, "One")
})

test("counts found, missed and wrong, and the gaps that were filled", () => {
  const { songs } = readTracklist(
    "0:00 A - One\n5:00 B - Two\n10:00 C - Three\n15:00 D - Four\n20:00 ID - ID"
  )
  const ours = judge(
    songs,
    [
      name("A", "One", [10, 290]),
      name("C", "Three", [610, 880]),
      name("X", "Nothing", [320, 330]),
      name("Y", "Maybe", [1300, 1400]),
    ],
    {}
  )
  const alone = tally(rowsFor(songs, ours, null), ours, null)
  assert.deepEqual(alone, { songs: 4, found: 2, wrong: 1, service: null })

  const theirs = judge(songs, [name("A", "One", [12, 24]), name("B", "Two", [310, 322])], {})
  const both = tally(rowsFor(songs, ours, theirs), ours, theirs)
  assert.deepEqual(both.service, { found: 2, wrong: 0, gaps: 2, filled: 1 })

  // It named nothing at all, which is not the same as having no results.
  const none = tally(rowsFor(songs, ours, []), ours, [])
  assert.deepEqual(none.service, { found: 0, wrong: 0, gaps: 4, filled: 2 })
  assert.deepEqual(sum([alone, both, none]), {
    songs: 12,
    found: 6,
    wrong: 3,
    service: { found: 2, wrong: 0, gaps: 6, filled: 3 },
  })
})
