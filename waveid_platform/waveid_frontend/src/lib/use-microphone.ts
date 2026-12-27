import { useCallback, useEffect, useRef, useState } from "react"

import { canAsk, LEAST, Microphone, securePage, whyNot } from "@/lib/microphone"
import { stopPreview } from "@/lib/preview"

/** Listens for a component, and lets go of the microphone when that leaves the page. */
export function useMicrophone(onHeard: (clip: File) => void) {
  const [state, setState] = useState<"off" | "asking" | "listening">("off")
  const [seconds, setSeconds] = useState(0)
  const [silent, setSilent] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  /** Where the microphone would work, if not here. */
  const [elsewhere, setElsewhere] = useState<string | null>(null)
  const [microphone, setMicrophone] = useState<Microphone | null>(null)
  const open = useRef<Microphone | null>(null)
  const asked = useRef<AbortController | null>(null)
  const heard = useRef(onHeard)
  useEffect(() => {
    heard.current = onHeard
  })

  const cancel = useCallback(() => {
    asked.current?.abort()
    open.current?.close()
    open.current = null
    setMicrophone(null)
    setState("off")
  }, [])

  /** Ends it and hands over what was heard. */
  const finish = useCallback(() => {
    const now = open.current
    if (!now) return
    const { seconds, silent } = now
    if (seconds >= LEAST && !silent) {
      const clip = now.stop()
      cancel()
      heard.current(clip)
      return
    }
    cancel()
    setProblem(
      silent
        ? "The microphone gave no sound. Check that it's switched on, then try again."
        : "The microphone stopped too soon. Try again."
    )
  }, [cancel])

  const start = useCallback(async () => {
    const asking = new AbortController()
    asked.current = asking
    // It would hear the app itself.
    stopPreview()
    setProblem(null)
    if (!canAsk()) {
      const page = await securePage()
      if (asking.signal.aborted) return
      setElsewhere(page)
      setProblem(
        page
          ? "Your browser only allows the microphone on WaveID's secure page. It warns you the first time, because this is your own computer and not a public website. Choose to continue."
          : whyNot(null)
      )
      return
    }
    setSeconds(0)
    setSilent(false)
    setState("asking")
    try {
      const now = await Microphone.open(asking.signal, finish)
      open.current = now
      setMicrophone(now)
      setState("listening")
    } catch (error) {
      if (asking.signal.aborted) return
      setProblem(whyNot(error))
      setState("off")
    }
  }, [finish])

  useEffect(() => {
    if (!microphone) return
    const timer = window.setInterval(() => {
      setSeconds(microphone.seconds)
      setSilent(microphone.silent && microphone.seconds > 2)
    }, 200)
    return () => window.clearInterval(timer)
  }, [microphone])

  useEffect(
    () => () => {
      asked.current?.abort()
      open.current?.close()
      open.current = null
    },
    []
  )

  return { state, seconds, silent, problem, elsewhere, level: microphone?.level, start, finish, cancel }
}
