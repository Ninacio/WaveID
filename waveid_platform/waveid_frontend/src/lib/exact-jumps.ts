import { restOfMp3 } from "@/lib/cut"

/** Frames of an MP3 to begin early: without any the first would be silent. */
const WARM_UP = 2

/** Makes an audio element that plays `file` go exactly where it is asked to. By itself a
 * browser can land seconds away in an MP3 and not know it, so this gives it the file from the
 * right frame on instead. Its times stay those of the whole file. Call what it returns when
 * the element is done with. */
export function jumpExactly(audio: HTMLAudioElement, file: File): () => void {
  const media = HTMLMediaElement.prototype
  const time = Object.getOwnPropertyDescriptor(media, "currentTime")!
  const length = Object.getOwnPropertyDescriptor(media, "duration")!
  /** The time in the file at which what is loaded begins, and the length of all of it. */
  let begins = 0
  let total: number | null = null
  let url: string | null = null
  /** Where it is on its way to, and that way. */
  let wanted: number | null = null
  let moving: Promise<void> | null = null
  /** The last press of play or pause is the one that counts. */
  let press = 0
  let done = false

  const tell = () => audio.dispatchEvent(new Event("timeupdate"))
  const open = (sound: Blob) => {
    const old = audio.src
    url = URL.createObjectURL(sound)
    audio.src = url
    if (old.startsWith("blob:")) URL.revokeObjectURL(old)
  }
  const move = async () => {
    while (!done && wanted !== null) {
      const to = wanted
      const rest = await restOfMp3(file, to, WARM_UP).catch(() => null)
      if (done) return
      // It has been dragged on meanwhile.
      if (wanted !== to) continue
      const playing = !audio.paused
      if (rest || total !== null) open(rest?.sound ?? file)
      begins = Math.max(0, rest?.begins ?? 0)
      total = rest?.total ?? null
      wanted = null
      if (!rest) time.set!.call(audio, to)
      if (playing) void media.play.call(audio).catch(() => undefined)
      tell()
    }
    moving = null
  }

  Object.defineProperties(audio, {
    currentTime: {
      configurable: true,
      get: () => wanted ?? begins + time.get!.call(audio),
      set: (to: number) => {
        wanted = to
        moving ??= move()
        tell()
      },
    },
    duration: { configurable: true, get: () => total ?? length.get!.call(audio) },
    play: {
      configurable: true,
      value: async () => {
        const mine = ++press
        // From its end it starts over, but what is loaded may not be the start.
        if (audio.ended && begins && wanted === null) audio.currentTime = 0
        await moving
        if (mine === press && !done) await media.play.call(audio)
      },
    },
    pause: {
      configurable: true,
      value: () => {
        press++
        media.pause.call(audio)
        // Opening the file again throws away the event that would tell of it.
        if (moving) audio.dispatchEvent(new Event("pause"))
      },
    },
  })
  return () => {
    done = true
    if (url) URL.revokeObjectURL(url)
  }
}
