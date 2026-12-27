/** Listens through the microphone and makes a WAV of it, so that everything that works with a
 * clip from a file works with it too. */

import { getHealth } from "@/lib/api"

/** The least worth searching for, and the most kept, in seconds. */
export const LEAST = 5
export const MOST = 600

/** The quietest sound that moves the sand all the way. A phone across the room is quiet. */
const QUIET = 0.03
/** How much of its loudness the loudest sound so far keeps from one piece to the next. */
const FORGET = 0.997
/** Below this the microphone is off or covered: even a quiet room is louder. */
const NOTHING = 0.0005

export const canAsk = () => window.isSecureContext && !!navigator.mediaDevices

const NEEDS_HTTPS =
  "Browsers only allow the microphone over https, or on the computer WaveID runs on. Record it with your phone's own recorder instead, then choose that file."

const WHY: Record<string, string> = {
  NotAllowedError:
    "The microphone is blocked. Allow it for this page in your browser's settings, then try again.",
  NotFoundError: "No microphone was found. Connect one, then try again.",
  NotReadableError: "Another app is using the microphone. Close it, then try again.",
}

/** This page at the server's secure address, if it has one. */
export async function securePage(): Promise<string | null> {
  const port = window.isSecureContext ? null : (await getHealth().catch(() => null))?.secure_port
  return port ? `https://${window.location.hostname}:${port}${window.location.pathname}` : null
}

export function whyNot(error: unknown): string {
  if (!canAsk()) return NEEDS_HTTPS
  return WHY[(error as Error)?.name] ?? "The microphone didn't start. Try again."
}

function wav(pieces: Int16Array<ArrayBuffer>[], rate: number): Blob {
  const size = pieces.reduce((sum, piece) => sum + piece.byteLength, 0)
  const head = new DataView(new ArrayBuffer(44))
  const name = (at: number, text: string) =>
    [...text].forEach((letter, i) => head.setUint8(at + i, letter.charCodeAt(0)))
  name(0, "RIFF")
  head.setUint32(4, 36 + size, true)
  name(8, "WAVEfmt ")
  head.setUint32(16, 16, true)
  head.setUint16(20, 1, true)
  head.setUint16(22, 1, true)
  head.setUint32(24, rate, true)
  head.setUint32(28, rate * 2, true)
  head.setUint16(32, 2, true)
  head.setUint16(34, 16, true)
  name(36, "data")
  head.setUint32(40, size, true)
  return new Blob([head, ...pieces], { type: "audio/wav" })
}

/** Without colons, which file names can't have everywhere. */
function nameNow(): string {
  const now = new Date()
  const two = (value: number) => String(value).padStart(2, "0")
  const day = [now.getFullYear(), two(now.getMonth() + 1), two(now.getDate())].join("-")
  return `Recording ${day} ${[now.getHours(), now.getMinutes(), now.getSeconds()].map(two).join(".")}.wav`
}

export class Microphone {
  private context: AudioContext
  private stream: MediaStream
  private pieces: Int16Array<ArrayBuffer>[] = []
  private samples = 0
  private loud = 0
  private loudest = QUIET
  private peak = 0
  private lock: WakeLockSentinel | null = null
  private closed = false

  private constructor(context: AudioContext, stream: MediaStream, onEnd: () => void) {
    this.context = context
    this.stream = stream
    const node = new AudioWorkletNode(context, "microphone")
    node.port.onmessage = ({ data }: MessageEvent<Int16Array<ArrayBuffer>>) => {
      if (this.closed) return
      this.take(data)
      if (this.seconds >= MOST) onEnd()
    }
    // Some browsers only run what leads to the speakers. It gives them silence.
    context.createMediaStreamSource(stream).connect(node).connect(context.destination)
    // It was unplugged, or no longer allowed.
    stream.getAudioTracks()[0].addEventListener("ended", onEnd)
    // A phone that goes to sleep stops listening.
    navigator.wakeLock
      ?.request("screen")
      .then((lock) => (this.closed ? lock.release() : void (this.lock = lock)))
      .catch(() => undefined)
  }

  /** Call it from a press, or some browsers won't start. `onEnd` is told when it can't go on. */
  static async open(signal: AbortSignal, onEnd: () => void): Promise<Microphone> {
    if (!canAsk()) throw new Error(NEEDS_HTTPS)
    const context = new AudioContext()
    let stream: MediaStream | null = null
    try {
      const ready = context.audioWorklet.addModule("/microphone.js")
      // It may fail while the browser still asks.
      ready.catch(() => undefined)
      // What makes speech clear takes music apart.
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      })
      await ready
      await context.resume()
      signal.throwIfAborted()
      return new Microphone(context, stream, onEnd)
    } catch (error) {
      stream?.getTracks().forEach((track) => track.stop())
      void context.close()
      throw error
    }
  }

  private take(piece: Int16Array<ArrayBuffer>) {
    this.pieces.push(piece)
    this.samples += piece.length
    let sum = 0
    for (const sample of piece) {
      sum += sample * sample
      this.peak = Math.max(this.peak, Math.abs(sample) / 32768)
    }
    this.loud = Math.sqrt(sum / piece.length) / 32768
    this.loudest = Math.max(QUIET, this.loud, this.loudest * FORGET)
  }

  get seconds() {
    return this.samples / this.context.sampleRate
  }

  get silent() {
    return this.peak < NOTHING
  }

  /** How loud it is next to the loudest lately, 0 to 1, so the sand moves to quiet music too.
   * The power keeps the noise of a room down and lets the beats jump. */
  level = () => (this.closed ? 0 : (this.loud / this.loudest) ** 1.6)

  /** The last `seconds` of what it heard, or all of it. It goes on listening. */
  recording(seconds = Infinity): File {
    const { sampleRate } = this.context
    let from = this.pieces.length
    for (let left = seconds * sampleRate; from > 0 && left > 0; ) left -= this.pieces[--from].length
    return new File([wav(this.pieces.slice(from), sampleRate)], nameNow(), { type: "audio/wav" })
  }

  /** Lets go of the microphone. */
  close() {
    if (this.closed) return
    this.closed = true
    this.stream.getTracks().forEach((track) => track.stop())
    void this.context.close()
    void this.lock?.release()
  }
}
