import {
  bentClip,
  CLIP_SECONDS,
  match,
  picture,
  RATE,
  type BenchRequest,
  type BenchResult,
  type BenchSetup,
  type Picture,
  type Song,
} from "@/lib/bench"

let songs: Song[] = []
let pictures: Picture[] = []

onmessage = ({ data }: MessageEvent<BenchSetup | BenchRequest>) => {
  if ("songs" in data) {
    songs = data.songs
    pictures = songs.map((song) => picture(song.samples))
    postMessage({ pictures })
    return
  }
  const samples = bentClip(songs[data.song], data.bend, data.part)
  const clip = picture(samples.subarray(0, CLIP_SECONDS * RATE))
  const result: BenchResult = { samples, clip, found: match(clip, pictures) }
  postMessage({ id: data.id, result })
}
