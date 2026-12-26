/** What the bench on the home page searches: parts of songs from the catalogue, or tunes
 * synthesised for the page where the catalogue has none of them. The songs' audio is never
 * part of the app itself. */

import { getCatalogue, getTrackAudioUrl } from "@/lib/api"
import { even, RATE, type Song } from "@/lib/bench"
import { GROUNDS, type Ground } from "@/lib/chladni"
import { mono } from "@/lib/loudness"

/** Seconds of each song. */
export const PART_SECONDS = 10
/** Where the clip is cut from in that part, far enough from its end for the fastest clip. */
const CUT = 3

const plate = (name: string): Ground => GROUNDS.find((ground) => ground.name === name)!

/** `start` is where a chorus comes round, on the beat. Each has a plate colour of its own here,
 * as the ones picked from their IDs can be the same. */
export const SONGS = [
  { name: "Do It", artist: "underscores", start: 62, bpm: 124, ground: plate("vermilion") },
  { name: "Halfcrazy", artist: "Musiq Soulchild", start: 66.57, bpm: 68, ground: plate("plum") },
  { name: "Noble", artist: "F3miii", start: 71.73, bpm: 93, ground: plate("mint") },
  { name: "Tattoos", artist: "Downtown Kayoto", start: 61.25, bpm: 95, ground: plate("sky") },
]

const plain = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "")

async function fromCatalogue(): Promise<Song[]> {
  const tracks = await getCatalogue()
  const loaded = await Promise.allSettled(
    SONGS.map(async (song): Promise<Song> => {
      const { name, artist, start } = song
      const track = tracks.find((t) => {
        const known = plain(`${t.artist ?? ""} ${t.title ?? ""} ${t.filename}`)
        return known.includes(plain(name)) && known.includes(plain(artist))
      })
      if (!track) throw new Error(`${name} is not in the catalogue.`)
      const response = await fetch(getTrackAudioUrl(track.track_id, start, PART_SECONDS))
      if (!response.ok) throw new Error(`Could not load ${name}.`)
      const context = new OfflineAudioContext(1, 1, RATE)
      const buffer = await context.decodeAudioData(await response.arrayBuffer())
      return { ...song, id: track.track_id, cut: CUT, samples: even(mono(buffer)) }
    })
  )
  return loaded.flatMap((result) => (result.status === "fulfilled" ? [result.value] : []))
}

interface Tune {
  name: string
  bpm: number
  ground: Ground
  /** Seconds between two steps of the lines below. */
  step: number
  /** Loudness of each overtone, and how fast a note fades. */
  overtones: number[]
  decay: number
  cut: number
  /** Notes as semitones above `key`; a dot rests. */
  key: number
  melody: string
  bass: string
}

const TUNES: Tune[] = [
  {
    name: "Marble Run",
    bpm: 120,
    ground: plate("vermilion"),
    step: 0.25,
    overtones: [1, 0.5, 0.28, 0.12, 0.06],
    decay: 4.5,
    cut: 2.25,
    key: 62,
    melody: "0 7 12 16 14 12 7 9 5 9 12 17 16 12 9 7 2 7 11 14 19 14 11 7 12 11 9 7 4 2 4 0",
    bass: "-12 . . -5 -12 . -8 . -7 . . -3 -7 . -5 . -10 . . -5 -13 . -10 . -12 . -8 . -5 . -12 .",
  },
  {
    name: "Night Bus",
    bpm: 93.75,
    ground: plate("plum"),
    step: 0.32,
    overtones: [1, 0.15, 0.6, 0.05, 0.3],
    decay: 2,
    cut: 3.2,
    key: 57,
    melody: "12 . 15 14 12 . 10 7 8 . 12 10 . 7 5 3 5 . 8 7 10 12 14 15 19 .",
    bass: "0 . . 0 . . -2 . -4 . . -4 . . -5 . -7 . . -7 . -5 . -2 0 .",
  },
  {
    name: "Paper Kites",
    bpm: 100,
    ground: plate("mint"),
    step: 0.2,
    overtones: [1, 0.05, 0.7, 0.02, 0.25, 0.1],
    decay: 3.2,
    cut: 1.6,
    key: 65,
    melody:
      "12 . 9 12 14 16 . . 12 9 . 5 10 . 7 10 12 14 . . 10 7 . 4 5 9 12 17 . 16 14 . 12 10 9 7 5 . . 0",
    bass: "-7 . . 0 . . -7 . . 0 . . -2 . . -5 . . -2 . . -5 . . -7 . . 0 . . -5 . . 0 . . -7 . . .",
  },
]

function play(tune: Tune): Float32Array<ArrayBuffer> {
  const melody = tune.melody.split(" ")
  const out = new Float32Array(Math.round(melody.length * tune.step * RATE))
  const lines = [
    { notes: melody, gain: 0.6, length: 0.9 },
    { notes: tune.bass.split(" "), gain: 0.5, length: 1.4 },
  ]
  for (const { notes, gain, length } of lines) {
    notes.forEach((note, index) => {
      if (note === ".") return
      const start = Math.round(index * tune.step * RATE)
      const end = Math.min(out.length, start + Math.round(length * RATE))
      const pitch = 440 * 2 ** ((tune.key + Number(note) - 69) / 12)
      tune.overtones.forEach((share, overtone) => {
        const turn = (2 * Math.PI * pitch * (overtone + 1)) / RATE
        for (let i = start; i < end; i++) {
          const age = (i - start) / RATE
          const swell = Math.min(1, age / 0.008, (end - i) / (0.025 * RATE))
          out[i] +=
            gain * share * swell * Math.exp(-age * tune.decay) * Math.sin(turn * (i - start))
        }
      })
    })
  }
  return out
}

let songs: Promise<Song[]> | null = null

/** Loaded once for the page. */
export function benchSongs(): Promise<Song[]> {
  songs ??= fromCatalogue()
    .catch(() => [])
    .then((found) =>
      found.length
        ? found
        : TUNES.map((tune) => ({
            id: tune.name,
            name: tune.name,
            bpm: tune.bpm,
            ground: tune.ground,
            start: 0,
            cut: tune.cut,
            samples: even(play(tune)),
          }))
    )
  return songs
}
