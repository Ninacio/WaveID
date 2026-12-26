import type { MixResponse, MixSection, QueryResponse } from "@/lib/api"
import { clipKey, saveClip, saveMix, saveResult, tidy } from "@/lib/saved-checks"

/** The list of past checks. Their full results are kept by `saved-checks`. */

const STORAGE_KEY = "waveid.queryHistory"
const MAX_ENTRIES = 20

export interface FoundSong {
  trackId: string
  filename: string
  confidence: MixSection["confidence_label"]
}

export interface QueryHistoryEntry {
  id: string
  filename: string
  timestamp: number
  /** Of the clip as a whole. */
  confidenceLabel: QueryResponse["confidence_label"]
  matchCount: number
  /** Missing from entries saved before tracks had their own figures. */
  trackId?: string
  topMatch: { filename: string; score: number } | null
  /** Which clip it was. Missing from entries saved before results were kept. */
  clip?: string
  /** What the scan found, in the order heard. Missing until it has found something out. */
  songs?: FoundSong[]
  /** Whether the scan got to the end, and if not, how many seconds in it stopped. */
  scanned?: boolean
  heard?: number
}

export function loadHistory(): QueryHistoryEntry[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    return Array.isArray(parsed) ? (parsed as QueryHistoryEntry[]) : []
  } catch {
    return []
  }
}

export function storeHistory(entries: QueryHistoryEntry[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(entries))
  } catch {
    // Private windows may refuse; the check itself still works.
  }
}

/** Checks taken off the list that can still be put back. */
export const undoable = new Set<QueryHistoryEntry[]>()

/** Drops the results and clips that no check needs any more. */
export function tidyChecks() {
  return tidy([...loadHistory(), ...[...undoable].flat()])
}

/** Resolves once the result is kept, or at once if this browser won't keep it. */
export async function keepResult(id: string, file: File, result: QueryResponse) {
  const top = result.matches[0]
  const entry: QueryHistoryEntry = {
    id,
    filename: file.name,
    timestamp: Date.now(),
    confidenceLabel: result.confidence_label,
    matchCount: result.matches.length,
    trackId: top?.track_id,
    topMatch: top ? { filename: top.filename, score: top.score } : null,
    clip: clipKey(file),
  }
  const next = [entry, ...loadHistory()].slice(0, MAX_ENTRIES)
  storeHistory(next)
  try {
    // Another check may have started by the time a big clip is stored, so the list is read again.
    await saveResult(id, result)
    await tidyChecks()
    await saveClip(file)
    await tidyChecks()
  } catch {
    // Out of room, or not allowed. Without its clip a check still shows what it found.
  }
}

const SURE = { high: 2, medium: 1, low: 0 }

/** Each song once, as surely as it was heard anywhere in the clip. */
function songsIn(sections: MixSection[]): FoundSong[] {
  const songs = new Map<string, FoundSong>()
  for (const { track_id, filename, confidence_label } of sections) {
    const known = songs.get(track_id)
    if (!known || SURE[confidence_label] > SURE[known.confidence]) {
      songs.set(track_id, { trackId: track_id, filename, confidence: confidence_label })
    }
  }
  return [...songs.values()]
}

export function keepMix(id: string, mix: MixResponse) {
  const entries = loadHistory()
  const entry = entries.find((e) => e.id === id)
  // A repeated scan doesn't count until it has got further than the one before.
  if (!entry || (!mix.done && (entry.scanned || mix.heard < (entry.heard ?? 0)))) return
  entry.songs = songsIn(mix.sections)
  entry.scanned = mix.done
  entry.heard = mix.heard
  storeHistory(entries)
  saveMix(id, mix).catch(() => undefined)
}
