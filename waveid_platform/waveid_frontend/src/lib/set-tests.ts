import { useMemo, useSyncExternalStore } from "react"
import { useQuery } from "@tanstack/react-query"

import {
  getCatalogue,
  queryMix,
  type CatalogueTrack,
  type MixResponse,
  type MixSection,
} from "@/lib/api"
import { trackName } from "@/lib/format"
import { readResults, readTracklist } from "@/lib/read-songs"
import { judge, rowsFor, sameSong, tally, type Links, type NamedSong } from "@/lib/set-score"
import { newId } from "@/lib/utils"

/** DJ sets with a known tracklist, kept in this browser, and the checks that run on them. */

export const SHARES = {
  mine: "I have the files",
  some: "I have some of them",
  none: "I have none of them",
}
export type Share = keyof typeof SHARES

interface CheckedSong {
  id: string
  /** As they were when the set was checked, for a song that has since been deleted. */
  title: string
  artist: string
  confidence: MixSection["confidence_label"]
  spans: [number, number][]
}

export interface SetTest {
  id: string
  name: string
  added: number
  share: Share
  tracklist: string
  /** What the paid service sent back, as it was pasted. */
  service: string
  /** The service was asked, and named nothing. */
  serviceEmpty: boolean
  checked: { duration: number; crate: number; songs: CheckedSong[] } | null
  links: { waveid: Links; service: Links }
}

const STORAGE_KEY = "waveid.setTests"
const NONE: SetTest[] = []

function load(): SetTest[] {
  try {
    const sets = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "[]")
    return Array.isArray(sets) ? sets : NONE
  } catch {
    return NONE
  }
}

let sets = load()
const listeners = new Set<() => void>()
const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => void listeners.delete(listener)
}
const tell = () => listeners.forEach((listener) => listener())

window.addEventListener("storage", (event) => {
  if (event.key !== STORAGE_KEY) return
  sets = load()
  tell()
})

let full = false
/** Whether the browser refused to keep the last change. */
export const useStorageFull = () => useSyncExternalStore(subscribe, () => full)

function store(next: SetTest[]) {
  sets = next
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sets))
    full = false
  } catch {
    full = true
  }
  tell()
}

export const useSets = () => useSyncExternalStore(subscribe, () => sets)

export function changeSet(id: string, change: Partial<SetTest>) {
  store(sets.map((set) => (set.id === id ? { ...set, ...change } : set)))
}

/** Without a choice, the name goes back to what was worked out for it. */
export function linkName(id: string, by: "waveid" | "service", name: string, choice?: string) {
  const set = sets.find((s) => s.id === id)
  if (!set) return
  const links = { ...set.links[by] }
  if (choice === undefined) delete links[name]
  else links[name] = choice
  changeSet(id, { links: { ...set.links, [by]: links } })
}

function addSet(filename: string, checked: SetTest["checked"] = null) {
  const set: SetTest = {
    id: newId(),
    name: trackName({ filename }),
    added: Date.now(),
    share: "mine",
    tracklist: "",
    service: "",
    serviceEmpty: false,
    checked,
    links: { waveid: {}, service: {} },
  }
  store([...sets, set])
  return set.id
}

function summarise(mix: MixResponse, catalogue: CatalogueTrack[]): SetTest["checked"] {
  const songs = new Map<string, CheckedSong>()
  const sure = ["low", "medium", "high"]
  for (const section of mix.sections) {
    const track = catalogue.find((t) => t.track_id === section.track_id)
    const span: [number, number] = [section.query_start, section.query_end]
    const known = songs.get(section.track_id)
    if (known) {
      known.spans.push(span)
      if (sure.indexOf(section.confidence_label) > sure.indexOf(known.confidence)) {
        known.confidence = section.confidence_label
      }
    } else {
      songs.set(section.track_id, {
        id: section.track_id,
        title: trackName(track ?? section),
        artist: track?.artist ?? "",
        confidence: section.confidence_label,
        spans: [span],
      })
    }
  }
  return { duration: mix.query_duration, crate: catalogue.length, songs: [...songs.values()] }
}

/** Starts from a set that was already checked. The same one is only added once. */
export async function addChecked(filename: string, mix: MixResponse) {
  const checked = summarise(mix, await getCatalogue())
  const name = trackName({ filename })
  const same = sets.find((set) => set.name === name && set.checked?.duration === mix.query_duration)
  return same?.id ?? addSet(filename, checked)
}

// ── Checks ──────────────────────────────────────────────────────────────────

export interface Run {
  file: File
  /** Missing while it waits for its turn. */
  stop?: AbortController
  progress?: MixResponse
  error?: string
}

let runs: ReadonlyMap<string, Run> = new Map()
export const useRuns = () => useSyncExternalStore(subscribe, () => runs)

function setRun(id: string, run: Run | null) {
  const next = new Map(runs)
  if (run) next.set(id, run)
  else next.delete(id)
  runs = next
  tell()
}

const isActive = (run: Run) => !run.error

const stay = (event: BeforeUnloadEvent) => event.preventDefault()

/** One at a time, as each uses most of the computer. They go on while other pages are open. */
async function next() {
  const active = [...runs].filter(([, run]) => isActive(run))
  if (active.length) window.addEventListener("beforeunload", stay)
  else window.removeEventListener("beforeunload", stay)
  if (!active.length || active.some(([, run]) => run.stop)) return
  const [id, { file }] = active[0]
  const stop = new AbortController()
  setRun(id, { file, stop })
  try {
    const mix = await queryMix(file, stop.signal, (progress) => {
      if (!stop.signal.aborted) setRun(id, { file, stop, progress })
    })
    const checked = summarise(mix, await getCatalogue())
    if (!stop.signal.aborted) {
      changeSet(id, { checked })
      setRun(id, null)
    }
  } catch (error) {
    if (!stop.signal.aborted) {
      const why = error instanceof Error ? error.message : "The check stopped."
      setRun(id, { file, error: why })
    }
  }
  void next()
}

export function checkSet(id: string, file: File) {
  setRun(id, { file })
  void next()
}

export function addFile(file: File) {
  const id = addSet(file.name)
  checkSet(id, file)
  return id
}

export function stopCheck(id: string) {
  const run = runs.get(id)
  if (!run) return
  setRun(id, null)
  run.stop?.abort()
  void next()
}

export function removeSet(id: string) {
  stopCheck(id)
  store(sets.filter((set) => set.id !== id))
}

// ── Scores ──────────────────────────────────────────────────────────────────

/** A service listens to pieces of about this length, in seconds. */
const PIECE = 12

function scoreSet(set: SetTest, catalogue: CatalogueTrack[] | undefined) {
  const list = readTracklist(set.tracklist)
  const byId = new Map(catalogue?.map((track) => [track.track_id, track]))
  const ours: NamedSong[] = (set.checked?.songs ?? []).map((song) => {
    const track = byId.get(song.id)
    return {
      key: song.id,
      title: track ? trackName(track) : song.title,
      artist: track ? track.artist : song.artist,
      spans: song.spans,
    }
  })
  const reply = readResults(set.service)
  const hasService = set.serviceEmpty || reply.songs.length > 0
  const theirs: NamedSong[] = reply.songs.map(({ key, title, artist, times }) => ({
    key,
    title,
    artist,
    spans: times.map((time) => [time, time + PIECE]),
  }))
  const waveid = judge(list.songs, ours, set.links.waveid)
  const service = hasService
    ? judge(list.songs, set.serviceEmpty ? [] : theirs, set.links.service)
    : null
  const rows = rowsFor(list.songs, waveid, service)
  // Which of the songs WaveID could have found at all.
  const inCrate = new Set(
    catalogue &&
      rows
        .filter(
          ({ song, waveid: found }) =>
            found ||
            catalogue.some((t) => sameSong(song, { title: trackName(t), artist: t.artist }))
        )
        .map(({ song }) => song.key)
  )
  return {
    set,
    list,
    reply,
    waveid,
    service,
    rows,
    inCrate,
    tally: tally(rows, waveid, service),
    /** Without both the tracklist and a finished check there is nothing to score. */
    ready: rows.length > 0 && set.checked !== null,
  }
}

export type SetScore = ReturnType<typeof scoreSet>

export function useScores(): SetScore[] {
  const all = useSets()
  const { data } = useQuery({ queryKey: ["catalogue"], queryFn: getCatalogue })
  return useMemo(() => all.map((set) => scoreSet(set, data)), [all, data])
}
