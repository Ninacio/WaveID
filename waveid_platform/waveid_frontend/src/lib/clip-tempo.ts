import { afterTags, cutWav } from "@/lib/cut"
import { cutM4a } from "@/lib/mp4"
import { TEMPO_RATE } from "@/lib/tempo"

/** Reads the tempo of one part of a clip, without decoding the rest: an hour of music
 * would take gigabytes. */

const SECONDS = 24
/** Long enough for `SECONDS` of the best MP3s. */
const MP3_BYTES = 40_000 * SECONDS

/** Roughly the right place, which is enough here and needs only that part of the file. */
async function roughCut(file: File, at: number) {
  const start = afterTags(new Uint8Array(await file.slice(0, 10).arrayBuffer()))
  const total = file.size - start
  const from = Math.max(0, Math.floor(Math.min(at * total, total - MP3_BYTES)))
  const bytes = await file.slice(start + from, start + from + MP3_BYTES).arrayBuffer()
  return { bytes, share: (at * total - from) / Math.min(total, MP3_BYTES) }
}

/** Beats per minute around `at`, a share of the clip from 0 to 1. Null if it has no
 * steady beat there, or the browser can't read the file. */
export async function clipTempo(file: File, at: number): Promise<number | null> {
  try {
    const place = (total: number) => Math.min(at * total, total - SECONDS)
    const cut = /\.wav$/i.test(file.name)
      ? await cutWav(file, place, SECONDS)
      : /\.m4a$/i.test(file.name)
        ? await cutM4a(file, place, SECONDS)
        : await roughCut(file, at)
    if (!cut) return null
    const share = "share" in cut ? cut.share : 0
    const decoded = await new OfflineAudioContext(1, 1, TEMPO_RATE).decodeAudioData(cut.bytes)
    const length = SECONDS * TEMPO_RATE
    const from = Math.floor(Math.min(share * decoded.length, decoded.length - length))
    const samples = decoded.getChannelData(0).slice(Math.max(0, from), Math.max(0, from) + length)
    const worker = new Worker(new URL("../workers/tempo.worker.ts", import.meta.url), {
      type: "module",
    })
    try {
      return await new Promise<number | null>((resolve, reject) => {
        worker.onmessage = ({ data }: MessageEvent<number | null>) => resolve(data)
        worker.onerror = reject
        worker.postMessage(samples, [samples.buffer])
      })
    } finally {
      worker.terminate()
    }
  } catch {
    return null
  }
}
