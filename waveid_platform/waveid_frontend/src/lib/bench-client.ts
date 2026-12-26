import type { Bend, BenchResult, BenchSetup, Part, Picture } from "@/lib/bench"
import { benchSongs } from "@/lib/bench-songs"

type Reply = { pictures: Picture[] } | { id: number; result: BenchResult }

let worker: Promise<Worker> | null = null
let next = 0
const waiting = new Map<number, (result: BenchResult) => void>()
let gotPictures: (pictures: Picture[]) => void
const pictures = new Promise<Picture[]>((resolve) => {
  gotPictures = resolve
})

async function open(): Promise<Worker> {
  const songs = await benchSongs()
  const made = new Worker(new URL("../workers/bench.worker.ts", import.meta.url), {
    type: "module",
  })
  made.onmessage = ({ data }: MessageEvent<Reply>) => {
    if ("pictures" in data) return gotPictures(data.pictures)
    waiting.get(data.id)?.(data.result)
    waiting.delete(data.id)
  }
  made.postMessage({ songs } satisfies BenchSetup)
  return made
}

const start = () => (worker ??= open())

/** The unbent songs, as spectrograms. */
export function songPictures(): Promise<Picture[]> {
  void start()
  return pictures
}

/** Bends a song's clip and looks for it among all the songs. */
export async function bendAndMatch(song: number, bend: Bend, part?: Part): Promise<BenchResult> {
  const ready = await start()
  const id = next++
  return new Promise((resolve) => {
    waiting.set(id, resolve)
    ready.postMessage({ id, song, bend, part })
  })
}
