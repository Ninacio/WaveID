import type { Cut } from "@/lib/cut"

/** Cuts one part out of an M4A, such as a voice memo, without decoding the rest. */

/** Frames a decoder needs before its sound is right. */
const WARM_UP = 4
const RATES = [
  96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
]

/** A box: four letters that say what it is, and what it holds. */
interface Box {
  name: string
  view: DataView
}

const nameAt = (view: DataView, at: number) =>
  String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)))

/** The length of a box and of what comes before its contents. A length of 0 means the rest. */
function sizeAt(view: DataView, at: number, rest: number) {
  const size = view.getUint32(at)
  if (size === 1) return { size: Number(view.getBigUint64(at + 8)), head: 16 }
  return { size: size || rest, head: 8 }
}

function boxesIn(view: DataView, from = 0): Box[] {
  const boxes: Box[] = []
  for (let at = from; at + 16 <= view.byteLength;) {
    const { size, head } = sizeAt(view, at, view.byteLength - at)
    if (size < head || at + size > view.byteLength) break
    const inside = new DataView(view.buffer, view.byteOffset + at + head, size - head)
    boxes.push({ name: nameAt(view, at + 4), view: inside })
    at += size
  }
  return boxes
}

function find(view: DataView | undefined, ...path: string[]): DataView | undefined {
  return path.reduce<DataView | undefined>(
    (inside, name) => inside && boxesIn(inside).find((box) => box.name === name)?.view,
    view
  )
}

/** The index at the start or end of the file. */
async function readIndex(file: File): Promise<DataView | null> {
  for (let at = 0; at + 16 <= file.size;) {
    const view = new DataView(await file.slice(at, at + 16).arrayBuffer())
    const { size, head } = sizeAt(view, 0, file.size - at)
    if (size < head) return null
    if (nameAt(view, 4) === "moov") {
      return new DataView(await file.slice(at + head, at + size).arrayBuffer())
    }
    at += size
  }
  return null
}

/** What a decoder has to know, from the "esds" box. Null unless it is ordinary AAC. */
function readFormat(esds: DataView) {
  let at = 4
  const open = () => {
    at++
    while (esds.getUint8(at++) & 0x80);
  }
  open()
  const flags = esds.getUint8(at + 2)
  at += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x20 ? 2 : 0)
  if (flags & 0x40) at += 1 + esds.getUint8(at)
  open()
  at += 13
  if (esds.getUint8(at) !== 5) return null
  open()
  const bits = esds.getUint16(at)
  const [type, rate, channels] = [bits >> 11, (bits >> 7) & 15, (bits >> 3) & 15]
  return type === 2 && rate < RATES.length && channels > 0 && channels < 8
    ? { rate, channels }
    : null
}

/** The place in the sound at which the file begins, which leaves out what the encoder put in
 * front. Null if it is put together from several parts. */
function beginning(edits: DataView | undefined): number | null {
  if (!edits) return 0
  const long = edits.getUint8(0) === 1
  const count = edits.getUint32(4)
  if (count !== 1) return count === 0 ? 0 : null
  const from = long ? Number(edits.getBigInt64(16)) : edits.getInt32(12)
  return from < 0 ? null : from
}

/** `place` turns the length of the file into where to start, all in seconds. Null if the file
 * isn't laid out as expected; the whole of it may still play. */
export async function cutM4a(
  file: File,
  place: (total: number) => number,
  seconds: number
): Promise<Cut | null> {
  try {
    const index = await readIndex(file)
    const track =
      index &&
      boxesIn(index).find(({ name, view }) => {
        const kind = name === "trak" && find(view, "mdia", "hdlr")
        return kind && nameAt(kind, 8) === "soun"
      })?.view
    if (!track) return null
    const times = find(track, "mdia", "mdhd")!
    const scale = times.getUint32(times.getUint8(0) === 1 ? 20 : 12)
    const table = find(track, "mdia", "minf", "stbl")
    const [kinds, lasts, groups, sizes] = ["stsd", "stts", "stsc", "stsz"].map((name) =>
      find(table, name)!
    )
    const far = find(table, "co64")
    const places = far ?? find(table, "stco")!
    const begins = beginning(find(track, "edts", "elst"))
    const sound = boxesIn(kinds, 8)[0]
    const esds = sound.name === "mp4a" && boxesIn(sound.view, 28).find((b) => b.name === "esds")
    const format = esds && readFormat(esds.view)
    const count = sizes.getUint32(8)
    if (!format || begins === null || !count) return null

    // Every frame but the last is as long as the first.
    const length = lasts.getUint32(12)
    const total = (count * length - begins) / scale
    const from = Math.max(0, place(total))
    const first = Math.max(0, Math.floor((from * scale + begins) / length) - WARM_UP)
    const end = Math.min(count, Math.ceil(((from + seconds) * scale + begins) / length) + 1)
    if (first >= end) return null

    const same = sizes.getUint32(4)
    const sizeOf = (frame: number) => same || sizes.getUint32(12 + 4 * frame)
    const starts: number[] = []
    let frame = 0
    for (let chunk = 0, group = 0; frame < end && chunk < places.getUint32(4); chunk++) {
      if (group + 1 < groups.getUint32(4) && groups.getUint32(20 + 12 * group) === chunk + 1) {
        group++
      }
      let at = far ? Number(places.getBigUint64(8 + 8 * chunk)) : places.getUint32(8 + 4 * chunk)
      for (let i = groups.getUint32(12 + 12 * group); i > 0 && frame < end; i--, frame++) {
        if (frame >= first) starts.push(at)
        at += sizeOf(frame)
      }
    }
    if (frame < end) return null

    const begin = Math.min(...starts)
    const last = Math.max(...starts.map((at, i) => at + sizeOf(first + i)))
    const bytes = new Uint8Array(await file.slice(begin, last).arrayBuffer())
    const lengths = starts.map((_, i) => sizeOf(first + i))
    const out = new Uint8Array(lengths.reduce((sum, size) => sum + size + 7, 0))
    let at = 0
    starts.forEach((start, i) => {
      const size = lengths[i] + 7
      // Each frame gets a header of its own, so that it plays without the index.
      out.set(
        [
          0xff,
          0xf1,
          0x40 | (format.rate << 2) | (format.channels >> 2),
          ((format.channels & 3) << 6) | (size >> 11),
          (size >> 3) & 0xff,
          ((size & 7) << 5) | 0x1f,
          0xfc,
        ],
        at
      )
      out.set(bytes.subarray(start - begin, start - begin + lengths[i]), at + 7)
      at += size
    })
    return { bytes: out.buffer, skip: (from * scale + begins - first * length) / scale }
  } catch {
    return null
  }
}
