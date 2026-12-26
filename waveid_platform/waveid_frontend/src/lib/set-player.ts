import { useCallback, useEffect, useId, useRef, useState } from "react"

import { audioContext, audioOutput } from "@/lib/audio"
import { restOfMp3 } from "@/lib/cut"
import type { Playing } from "@/components/query/compare-player"

/** Frames of an MP3 to begin early: without any the first would be silent. */
const WARM_UP = 2

/** Plays a whole clip from wherever it is asked to. The browser streams the file, as an
 * hour of decoded sound would not fit in its memory. */
export function useSetPlayer(file: File, others: Playing) {
  const id = useId()
  const element = useRef<HTMLAudioElement | null>(null)
  /** The time in the clip at which what is loaded begins. */
  const begins = useRef(0)
  /** Where it is on its way to, and that way. */
  const wanted = useRef<number | null>(null)
  const moving = useRef<Promise<void> | null>(null)
  /** Whether it plays on once it is there. */
  const going = useRef(false)
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    setTime(0)
    setFailed(false)
    return () => {
      const audio = element.current
      if (!audio) return
      element.current = null
      begins.current = 0
      wanted.current = null
      moving.current = null
      going.current = false
      audio.pause()
      const url = audio.src
      audio.removeAttribute("src")
      URL.revokeObjectURL(url)
      setPlaying(false)
    }
  }, [file])

  const ready = useCallback(() => {
    if (element.current) return element.current
    const audio = new Audio(URL.createObjectURL(file))
    audioContext().createMediaElementSource(audio).connect(audioOutput())
    const now = (change: () => void) => () => {
      if (element.current === audio) change()
    }
    audio.addEventListener(
      "play",
      now(() => setPlaying(true))
    )
    audio.addEventListener(
      "pause",
      now(() => {
        going.current = false
        setPlaying(false)
      })
    )
    audio.addEventListener(
      "timeupdate",
      now(() => {
        if (wanted.current === null) setTime(begins.current + audio.currentTime)
      })
    )
    audio.addEventListener(
      "error",
      now(() => {
        setPlaying(false)
        setFailed(true)
      })
    )
    element.current = audio
    return audio
  }, [file])

  const move = useCallback(
    async (audio: HTMLAudioElement) => {
      const here = () => element.current === audio
      while (here() && wanted.current !== null) {
        const to = wanted.current
        const rest = await restOfMp3(file, to, WARM_UP).catch(() => null)
        if (!here()) return
        // It has been dragged on meanwhile.
        if (wanted.current !== to) continue
        if (rest || begins.current) {
          const old = audio.src
          audio.src = URL.createObjectURL(rest?.sound ?? file)
          URL.revokeObjectURL(old)
        }
        begins.current = Math.max(0, rest?.begins ?? 0)
        if (!rest) audio.currentTime = to
        wanted.current = null
        if (going.current) await audio.play().catch(() => undefined)
      }
      if (here()) moving.current = null
    },
    [file]
  )
  const seek = useCallback(
    (to: number) => {
      const audio = ready()
      wanted.current = to
      setTime(to)
      moving.current ??= move(audio)
    },
    [ready, move]
  )
  const pause = useCallback(() => {
    going.current = false
    element.current?.pause()
    setPlaying(false)
  }, [])
  const play = useCallback(
    async (from?: number) => {
      const audio = ready()
      if (from !== undefined) seek(from)
      else if (audio.ended && wanted.current === null) seek(0)
      going.current = true
      await audioContext().resume()
      await moving.current
      if (!going.current || element.current !== audio) return
      // Pausing before it has started is not a failure; the "error" event tells of those.
      await audio.play().catch(() => undefined)
    },
    [ready, seek]
  )
  /** The exact moment, for drawing; `time` only changes a few times a second. */
  const now = useCallback(
    () => wanted.current ?? begins.current + (element.current?.currentTime ?? 0),
    []
  )

  const { now: other, set } = others
  useEffect(() => {
    if (!playing) return
    set(id, true)
    return () => set(id, false)
  }, [playing, set, id])
  // Another player on the page has started.
  useEffect(() => {
    if (other && other !== id) pause()
  }, [other, id, pause])

  return { playing, time, failed, play, pause, seek, now }
}

export type SetPlayer = ReturnType<typeof useSetPlayer>
