import type { MixResponse, QueryResponse } from "@/lib/api"

/** Keeps the full results of past checks, and the clips themselves, in this browser. */

export interface SavedCheck {
  result: QueryResponse
  /** Null if the clip was too short to scan, or the scan never got going. */
  mix: MixResponse | null
  /** Null once it has made way for newer clips. */
  file: File | null
}

const RESULTS = "results"
const MIXES = "mixes"
const CLIPS = "clips"
/** Clips are kept, newest first, until they take up this much. */
export const ROOM = 1024 ** 3

interface Clip {
  file: File
  /** When it was last checked. */
  used: number
}

let opening: Promise<IDBDatabase> | null = null

function open(): Promise<IDBDatabase> {
  opening ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open("waveid", 1)
    request.onupgradeneeded = () => {
      for (const name of [RESULTS, MIXES, CLIPS]) request.result.createObjectStore(name)
    }
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  }).catch((error) => {
    opening = null
    throw error
  })
  return opening
}

function answer<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result)
    request.onerror = () => reject(request.error)
  })
}

async function write(names: string[], change: (store: (name: string) => IDBObjectStore) => void) {
  const work = (await open()).transaction(names, "readwrite")
  change((name) => work.objectStore(name))
  await new Promise<void>((resolve, reject) => {
    work.oncomplete = () => resolve()
    work.onerror = work.onabort = () => reject(work.error)
  })
}

/** The same file checked twice is kept once. */
export function clipKey(file: File): string {
  return `${file.name}|${file.size}|${file.lastModified}`
}

export async function saveResult(id: string, result: QueryResponse) {
  await write([RESULTS], (store) => store(RESULTS).put(result, id))
}

export async function saveMix(id: string, mix: MixResponse) {
  await write([MIXES], (store) => store(MIXES).put(mix, id))
}

export async function saveClip(file: File) {
  const clip: Clip = { file, used: Date.now() }
  await write([CLIPS], (store) => store(CLIPS).put(clip, clipKey(file)))
}

/** Drops everything the given checks don't need, and the oldest clips if there are too many. */
export async function tidy(checks: { id: string; clip?: string }[]) {
  const ids = new Set(checks.map((c) => c.id))
  const wanted = new Set(checks.map((c) => c.clip))
  const work = (await open()).transaction([RESULTS, MIXES, CLIPS])
  const [results, mixes, keys, clips] = await Promise.all([
    answer(work.objectStore(RESULTS).getAllKeys()),
    answer(work.objectStore(MIXES).getAllKeys()),
    answer(work.objectStore(CLIPS).getAllKeys()),
    answer(work.objectStore(CLIPS).getAll() as IDBRequest<Clip[]>),
  ])
  let room = ROOM
  const old = clips
    .map((clip, i) => ({ key: keys[i], used: clip.used, size: clip.file.size }))
    .sort((a, b) => b.used - a.used)
    .filter(({ key, size }) => !wanted.has(key as string) || (room -= size) < 0)
  await write([RESULTS, MIXES, CLIPS], (store) => {
    for (const id of results) if (!ids.has(id as string)) store(RESULTS).delete(id)
    for (const id of mixes) if (!ids.has(id as string)) store(MIXES).delete(id)
    for (const { key } of old) store(CLIPS).delete(key)
  })
}

/** How much the clips of these checks take up, in bytes. */
export async function clipBytes(checks: { clip?: string }[]): Promise<number> {
  const wanted = new Set(checks.map((c) => c.clip))
  const work = (await open()).transaction(CLIPS)
  const [keys, clips] = await Promise.all([
    answer(work.objectStore(CLIPS).getAllKeys()),
    answer(work.objectStore(CLIPS).getAll() as IDBRequest<Clip[]>),
  ])
  return clips.reduce(
    (sum, { file }, i) => sum + (wanted.has(keys[i] as string) ? file.size : 0),
    0
  )
}

export async function readCheck(id: string, clip?: string): Promise<SavedCheck | null> {
  const work = (await open()).transaction([RESULTS, MIXES, CLIPS])
  const [result, mix, kept] = await Promise.all([
    answer(work.objectStore(RESULTS).get(id) as IDBRequest<QueryResponse | undefined>),
    answer(work.objectStore(MIXES).get(id) as IDBRequest<MixResponse | undefined>),
    clip ? answer(work.objectStore(CLIPS).get(clip) as IDBRequest<Clip | undefined>) : undefined,
  ])
  return result ? { result, mix: mix ?? null, file: kept?.file ?? null } : null
}
