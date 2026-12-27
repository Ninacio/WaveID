/** Cuts one part out of an M4A, which is what phones record, without decoding the rest. The
 * file has a list of where each frame of sound lies. The part's frames are given the headers of
 * a plain AAC stream, which browsers decode on its own. */

/** Frames an AAC decoder needs before its sound is right. */
const WARM_UP = 3
const HEADER = 7
/** The commonest kind of AAC, and the two that add to it. A decoder finds the addition by itself. */
const LOW_COMPLEXITY = 2
const WITH_ADDITIONS = [5, 29]

interface Box {
  name: string
  /** Its contents. */
  from: number
  to: number
}

interface Frames {
  /** Where each frame lies in the file, and its size in bytes. */
  starts: number[]
  sizes: number[]
  /** Seconds in a frame. */
  each: number
  /** Seconds of silence in front of the sound. */
  extra: number
  rateIndex: number
  channels: number
}

const nameAt = (view: DataView, at: number) =>
  String.fromCharCode(...[0, 1, 2, 3].map((i) => view.getUint8(at + i)))

function boxes(view: DataView, from: number, to: number): Box[] {
  const found: Box[] = []
  for (let at = from; at + 8 <= to;) {
    const size = view.getUint32(at) || to - at
    if (size < 8 || at + size > to) break
    found.push({ name: nameAt(view, at + 4), from: at + 8, to: at + size })
    at += size
  }
  return found
}

function inside(view: DataView, box: Box, ...path: string[]): Box | null {
  let here: Box | undefined = box
  for (const name of path) {
    here = here && boxes(view, here.from, here.to).find((child) => child.name === name)
  }
  return here ?? null
}

/** The part of the file that describes the sound. It can come before or after the sound. */
async function readIndex(file: File): Promise<DataView | null> {
  for (let at = 0; at + 8 <= file.size;) {
    const head = new DataView(await file.slice(at, at + 16).arrayBuffer())
    let size = head.getUint32(0)
    let start = 8
    if (size === 1 && head.byteLength === 16) {
      size = Number(head.getBigUint64(8))
      start = 16
    } else if (size === 0) size = file.size - at
    if (size < start) return null
    if (nameAt(head, 4) === "moov") {
      return new DataView(await file.slice(at + start, at + size).arrayBuffer())
    }
    at += size
  }
  return null
}

/** The rate and channels from the box that says how the sound was encoded. */
function readEncoding(view: DataView, table: Box) {
  const kinds = inside(view, table, "stsd")
  const entry = kinds && boxes(view, kinds.from + 8, kinds.to)[0]
  if (entry?.name !== "mp4a") return null
  const older = view.getUint16(entry.from + 8) === 1 ? 16 : 0
  const about = boxes(view, entry.from + 28 + older, entry.to).find((box) => box.name === "esds")
  if (!about) return null
  // Descriptions inside one another, each with a tag and a length of up to four bytes.
  let at = about.from + 4
  const open = (tag: number) => {
    if (view.getUint8(at++) !== tag) return false
    while (view.getUint8(at++) & 0x80);
    return true
  }
  if (!open(3)) return null
  const flags = view.getUint8(at + 2)
  if (flags & 0x40) return null
  at += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x20 ? 2 : 0)
  if (!open(4)) return null
  at += 13
  if (!open(5)) return null
  const bits = view.getUint16(at)
  const kind = bits >> 11
  const rateIndex = (bits >> 7) & 15
  const channels = (bits >> 3) & 15
  if (kind !== LOW_COMPLEXITY && !WITH_ADDITIONS.includes(kind)) return null
  return rateIndex > 12 || !channels || channels > 7 ? null : { rateIndex, channels }
}

/** Seconds to leave out at the start, or null if parts were cut out of the recording, which
 * makes its times differ from those of its frames. */
function readExtra(view: DataView, track: Box, scale: number): number | null {
  const edits = inside(view, track, "edts", "elst")
  if (!edits) return 0
  if (view.getUint32(edits.from + 4) !== 1) return null
  const long = view.getUint8(edits.from) === 1
  const start = long
    ? Number(view.getBigInt64(edits.from + 16))
    : view.getInt32(edits.from + 12)
  return start < 0 ? null : start / scale
}

async function findFrames(file: File): Promise<Frames | null> {
  const view = await readIndex(file)
  if (!view) return null
  const track = boxes(view, 0, view.byteLength).find((box) => {
    const kind = box.name === "trak" && inside(view, box, "mdia", "hdlr")
    return kind && nameAt(view, kind.from + 8) === "soun"
  })
  if (!track) return null
  const clock = inside(view, track, "mdia", "mdhd")
  const table = inside(view, track, "mdia", "minf", "stbl")
  if (!clock || !table) return null
  const scale = view.getUint32(clock.from + (view.getUint8(clock.from) === 1 ? 20 : 12))
  const encoding = readEncoding(view, table)
  const extra = readExtra(view, track, scale)
  const lengths = inside(view, table, "stts")
  const sizeList = inside(view, table, "stsz")
  const groups = inside(view, table, "stsc")
  const near = inside(view, table, "stco")
  const far = inside(view, table, "co64")
  const places = near ?? far
  if (!encoding || extra === null || !lengths || !sizeList || !groups || !places) return null

  const count = view.getUint32(sizeList.from + 8)
  const same = view.getUint32(sizeList.from + 4)
  if (!count || view.getUint32(lengths.from + 4) < 1) return null
  // All frames last the same, but for the last one or two.
  if (view.getUint32(lengths.from + 8) < count - 2) return null
  const sizes = Array.from(
    { length: count },
    (_, i) => same || view.getUint32(sizeList.from + 12 + 4 * i)
  )
  const starts: number[] = []
  const chunks = view.getUint32(places.from + 4)
  const runs = view.getUint32(groups.from + 4)
  let run = 0
  for (let chunk = 1; chunk <= chunks; chunk++) {
    while (run + 1 < runs && view.getUint32(groups.from + 8 + 12 * (run + 1)) <= chunk) run++
    const held = view.getUint32(groups.from + 12 + 12 * run)
    let at = near
      ? view.getUint32(near.from + 8 + 4 * (chunk - 1))
      : Number(view.getBigUint64(places.from + 8 + 8 * (chunk - 1)))
    for (let i = 0; i < held && starts.length < count; i++) {
      starts.push(at)
      at += sizes[starts.length - 1]
    }
  }
  if (starts.length < count) return null
  return { starts, sizes, each: view.getUint32(lengths.from + 12) / scale, extra, ...encoding }
}

const known = new WeakMap<File, Promise<Frames | null>>()

function framesOf(file: File) {
  let frames = known.get(file)
  if (!frames) {
    // One that isn't written as expected is played whole instead.
    frames = findFrames(file).catch(() => null)
    known.set(file, frames)
  }
  return frames
}

/** `place` turns the length of the file into where to start, all in seconds. Null if the
 * recording isn't AAC, or was edited. */
export async function cutM4a(
  file: File,
  place: (total: number) => number,
  seconds: number
): Promise<{ bytes: ArrayBuffer; skip: number } | null> {
  const frames = await framesOf(file)
  if (!frames) return null
  const { starts, sizes, each, extra, rateIndex, channels } = frames
  const from = Math.max(0, place(starts.length * each - extra)) + extra
  const begin = Math.max(0, Math.floor(from / each) - WARM_UP)
  const end = Math.min(starts.length, Math.ceil((from + seconds) / each) + 1)
  if (begin >= end) return null
  const wanted = Array.from({ length: end - begin }, (_, i) => begin + i)
  const first = Math.min(...wanted.map((i) => starts[i]))
  const last = Math.max(...wanted.map((i) => starts[i] + sizes[i]))
  const sound = new Uint8Array(await file.slice(first, last).arrayBuffer())
  const out = new Uint8Array(wanted.reduce((sum, i) => sum + sizes[i] + HEADER, 0))
  let at = 0
  for (const i of wanted) {
    const length = sizes[i] + HEADER
    out.set([
      0xff,
      0xf1,
      ((LOW_COMPLEXITY - 1) << 6) | (rateIndex << 2) | (channels >> 2),
      ((channels & 3) << 6) | (length >> 11),
      (length >> 3) & 0xff,
      ((length & 7) << 5) | 0x1f,
      0xfc,
    ], at)
    out.set(sound.subarray(starts[i] - first, starts[i] - first + sizes[i]), at + HEADER)
    at += length
  }
  return { bytes: out.buffer, skip: from - begin * each }
}
