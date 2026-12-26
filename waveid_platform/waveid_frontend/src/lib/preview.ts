import { useSyncExternalStore } from "react"

import { getTrackFileUrl } from "@/lib/api"
import { audioContext, audioOutput } from "@/lib/audio"

/** Plays one catalogue track at a time, wherever its play button is. */

interface State {
  trackId: string | null
  playing: boolean
  time: number
  failed: boolean
}

let state: State = { trackId: null, playing: false, time: 0, failed: false }
let element: HTMLAudioElement | null = null
const listeners = new Set<() => void>()

function set(patch: Partial<State>) {
  state = { ...state, ...patch }
  listeners.forEach((listener) => listener())
}

function player(): HTMLAudioElement {
  if (element) return element
  element = new Audio()
  audioContext().createMediaElementSource(element).connect(audioOutput())
  element.addEventListener("play", () => set({ playing: true, failed: false }))
  element.addEventListener("pause", () => set({ playing: false }))
  element.addEventListener("timeupdate", () => set({ time: element?.currentTime ?? 0 }))
  element.addEventListener("error", () => {
    if (state.trackId) set({ playing: false, failed: true })
  })
  return element
}

export async function togglePreview(trackId: string) {
  const audio = player()
  if (state.trackId === trackId && state.playing) return audio.pause()
  await playPreview(trackId)
}

export async function playPreview(trackId: string, from?: number) {
  const audio = player()
  await audioContext().resume()
  if (state.trackId !== trackId) {
    set({ trackId, time: from ?? 0, failed: false })
    audio.src = getTrackFileUrl(trackId)
  }
  if (from !== undefined) audio.currentTime = from
  // A press on another track cancels this one; that is not a failure.
  await audio.play().catch(() => undefined)
}

export function stopPreview() {
  element?.pause()
}

export function usePreview(): State {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    () => state
  )
}
