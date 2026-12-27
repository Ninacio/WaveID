import { useCallback, useEffect, useRef, useState } from "react"

import { queryClip, type QueryResponse } from "@/lib/api"
import {
  CHECK_SECONDS,
  checkDue,
  keepListen,
  SONG_SECONDS,
  wantedListen,
  type ListenFor,
} from "@/lib/keep-listening"
import { canAsk, LEAST, Microphone, securePage, whyNot } from "@/lib/microphone"
import { stopPreview } from "@/lib/preview"

/** Listens for a component, and lets go of the microphone when that leaves the page. For one song
 * it checks as it goes, and hands over the part that gave a sure answer along with the answer. */
export function useMicrophone(onHeard: (clip: File, result?: QueryResponse) => void) {
  const [state, setState] = useState<"off" | "asking" | "listening">("off")
  const [seconds, setSeconds] = useState(0)
  const [silent, setSilent] = useState(false)
  const [listenFor, setListenFor] = useState(wantedListen)
  /** Whether a check has come back without a sure answer. */
  const [unsure, setUnsure] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  /** Where the microphone would work, if not here. */
  const [elsewhere, setElsewhere] = useState<string | null>(null)
  const [microphone, setMicrophone] = useState<Microphone | null>(null)
  const open = useRef<Microphone | null>(null)
  const asked = useRef<AbortController | null>(null)
  const heard = useRef(onHeard)
  const wanted = useRef(listenFor)
  useEffect(() => {
    heard.current = onHeard
    wanted.current = listenFor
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
      const clip = now.recording()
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
    setUnsure(false)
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
    const over = new AbortController()
    let last = 0
    let checking = false
    const check = async () => {
      checking = true
      last = microphone.seconds
      const clip = microphone.recording(CHECK_SECONDS)
      try {
        const result = await queryClip(clip, over.signal)
        if (over.signal.aborted || wanted.current !== "song") return
        if (result.confidence_label === "high") {
          cancel()
          heard.current(clip, result)
        } else setUnsure(true)
      } catch {
        // The check of the whole recording at the end says what is wrong.
      } finally {
        checking = false
      }
    }
    const timer = window.setInterval(() => {
      const { seconds, silent } = microphone
      setSeconds(seconds)
      setSilent(silent && seconds > 2)
      if (wanted.current !== "song") return
      if (seconds >= SONG_SECONDS) finish()
      else if (!checking && !silent && checkDue(seconds, last)) void check()
    }, 200)
    return () => {
      over.abort()
      window.clearInterval(timer)
    }
  }, [microphone, cancel, finish])

  useEffect(
    () => () => {
      asked.current?.abort()
      open.current?.close()
      open.current = null
    },
    []
  )

  const listenTo = (choice: ListenFor) => {
    keepListen(choice)
    setListenFor(choice)
  }

  return {
    state,
    seconds,
    silent,
    unsure,
    problem,
    elsewhere,
    listenFor,
    listenTo,
    level: microphone?.level,
    start,
    finish,
    cancel,
  }
}
