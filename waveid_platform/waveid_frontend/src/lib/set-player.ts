import { useCallback, useEffect, useId, useRef, useState } from "react"

import { audioContext, audioOutput } from "@/lib/audio"
import { jumpExactly } from "@/lib/exact-jumps"
import type { Playing } from "@/components/query/compare-player"

/** Plays a whole clip from wherever it is asked to. The browser streams the file, as an
 * hour of decoded sound would not fit in its memory. */
export function useSetPlayer(file: File, others: Playing) {
  const id = useId()
  const element = useRef<HTMLAudioElement | null>(null)
  const release = useRef<() => void>(undefined)
  /** Whether play was pressed after pause. */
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
      going.current = false
      audio.pause()
      const url = audio.src
      audio.removeAttribute("src")
      URL.revokeObjectURL(url)
      release.current?.()
      setPlaying(false)
    }
  }, [file])

  const ready = useCallback(() => {
    if (element.current) return element.current
    const audio = new Audio(URL.createObjectURL(file))
    release.current = jumpExactly(audio, file)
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
      now(() => setPlaying(false))
    )
    audio.addEventListener(
      "timeupdate",
      now(() => setTime(audio.currentTime))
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

  const seek = useCallback(
    (to: number) => {
      ready().currentTime = to
      setTime(to)
    },
    [ready]
  )
  const pause = useCallback(() => {
    going.current = false
    element.current?.pause()
  }, [])
  const play = useCallback(
    async (from?: number) => {
      const audio = ready()
      if (from !== undefined) seek(from)
      going.current = true
      await audioContext().resume()
      if (!going.current || element.current !== audio) return
      // Pausing before it has started is not a failure; the "error" event tells of those.
      await audio.play().catch(() => undefined)
    },
    [ready, seek]
  )
  /** The exact moment, for drawing; `time` only changes a few times a second. */
  const now = useCallback(() => element.current?.currentTime ?? 0, [])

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
