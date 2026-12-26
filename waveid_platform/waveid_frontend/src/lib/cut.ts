/** Cuts one part out of a sound file without decoding the rest: an hour of music would
 * take gigabytes. */

/** Frames an MP3 decoder needs before its sound is right. */
const WARM_UP = 10
/** Samples an MP3 decoder adds in front of the sound. */
const DECODER_DELAY = 529

const BITRATES = {
  new: [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
  old: [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
}

interface Frame {
  length: number
  samples: number
  rate: number
  mono: boolean
  old: boolean
}

function readFrame(bytes: Uint8Array, at: number): Frame | null {
  if (at + 4 > bytes.length || bytes[at] !== 0xff || (bytes[at + 1] & 0xe0) !== 0xe0) return null
  const version = (bytes[at + 1] >> 3) & 3
  const layer = (bytes[at + 1] >> 1) & 3
  const bitrate = bytes[at + 2] >> 4
  const speed = (bytes[at + 2] >> 2) & 3
  if (version === 1 || layer !== 1 || bitrate === 0 || bitrate === 15 || speed === 3) return null
  const old = version !== 3
  const rate = [44100, 48000, 32000][speed] / (version === 3 ? 1 : version === 2 ? 2 : 4)
  const samples = old ? 576 : 1152
  const bits = BITRATES[old ? "old" : "new"][bitrate] * 1000
  return {
    length: Math.floor((samples / 8) * (bits / rate)) + ((bytes[at + 2] >> 1) & 1),
    samples,
    rate,
    mono: bytes[at + 3] >> 6 === 3,
    old,
  }
}

/** Where an MP3's sound starts: covers and tags come first, and can be large. */
export function afterTags(head: Uint8Array): number {
  if (String.fromCharCode(...head.subarray(0, 3)) !== "ID3") return 0
  return 10 + ((head[6] << 21) | (head[7] << 14) | (head[8] << 7) | head[9])
}

export interface Cut {
  bytes: ArrayBuffer
  /** Seconds into the cut at which the wanted part begins. */
  skip: number
}

/** Counts every frame up to the part, since the size of a file says little about time. */
export async function cutMp3(file: File, from: number, seconds: number): Promise<Cut | null> {
  const bytes = new Uint8Array(await file.arrayBuffer())
  const starts: number[] = []
  let first: Frame | null = null
  let extra = 0
  let last = Infinity
  for (let at = afterTags(bytes); at < bytes.length && starts.length < last;) {
    const frame = readFrame(bytes, at)
    const next = frame && readFrame(bytes, at + frame.length)
    if (!frame || (!next && at + frame.length < bytes.length - 256 && !first)) {
      at++
      continue
    }
    if (!first) {
      first = frame
      const info = at + 4 + (frame.old ? (frame.mono ? 9 : 17) : frame.mono ? 17 : 32)
      const name = String.fromCharCode(...bytes.subarray(info, info + 4))
      const isInfo = name === "Xing" || name === "Info"
      // The encoder notes how much silence it put in front.
      if (isInfo && bytes[info + 120]) {
        extra = ((bytes[info + 141] << 4) | (bytes[info + 142] >> 4)) + DECODER_DELAY
      }
      last = Math.ceil(((from + seconds) * frame.rate + extra) / frame.samples) + 3
      if (isInfo) {
        at += frame.length
        continue
      }
    }
    starts.push(at)
    at += frame.length
  }
  if (!first) return null
  const wanted = from * first.rate + extra
  const begin = Math.max(0, Math.floor(wanted / first.samples) - WARM_UP)
  if (begin >= starts.length) return null
  const end = starts.length < last ? bytes.length : starts[starts.length - 1]
  return {
    bytes: bytes.slice(starts[begin], end).buffer,
    skip: (wanted - begin * first.samples) / first.rate,
  }
}

/** `place` turns the length of the file into where to start, all in seconds. */
export async function cutWav(
  file: File,
  place: (total: number) => number,
  seconds: number
): Promise<Cut | null> {
  const head = new DataView(await file.slice(0, 65536).arrayBuffer())
  const name = (offset: number) => String.fromCharCode(...new Uint8Array(head.buffer, offset, 4))
  if (head.byteLength < 44 || name(0) !== "RIFF") return null
  let format: Uint8Array | null = null
  for (let offset = 12; offset + 8 <= head.byteLength;) {
    const size = head.getUint32(offset + 4, true)
    if (name(offset) === "fmt " && offset + 8 + size <= head.byteLength) {
      format = new Uint8Array(head.buffer, offset, 8 + size)
    }
    if (name(offset) === "data" && format) {
      const fields = new DataView(format.buffer, format.byteOffset)
      const perSecond = fields.getUint32(16, true)
      const frame = fields.getUint16(20, true) || 1
      const start = offset + 8
      const total = Math.min(size, file.size - start)
      const wanted = Math.min(place(total / perSecond) * perSecond, total - frame)
      const from = Math.floor(Math.max(0, wanted) / frame) * frame
      const length = Math.min(total - from, Math.ceil((perSecond * seconds) / frame) * frame)
      const sound = await file.slice(start + from, start + from + length).arrayBuffer()
      const out = new Uint8Array(12 + format.length + 8 + sound.byteLength)
      const view = new DataView(out.buffer)
      out.set(new TextEncoder().encode("RIFF\0\0\0\0WAVE"))
      view.setUint32(4, out.length - 8, true)
      out.set(format, 12)
      out.set(new TextEncoder().encode("data"), 12 + format.length)
      view.setUint32(16 + format.length, sound.byteLength, true)
      out.set(new Uint8Array(sound), 20 + format.length)
      return { bytes: out.buffer, skip: 0 }
    }
    offset += 8 + size + (size % 2)
  }
  return null
}
