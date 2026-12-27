/**
 * Typed client for the WaveID FastAPI backend.
 *
 * In dev, requests are proxied to the backend by Vite (see vite.config.ts).
 * In production, set VITE_API_BASE to the backend origin if it differs.
 */

const API_BASE = import.meta.env.VITE_API_BASE ?? ""
const API_KEY_STORAGE = "waveid.apiKey"

export function getApiKey(): string {
  return localStorage.getItem(API_KEY_STORAGE) ?? ""
}

export function setApiKey(key: string): void {
  if (key) localStorage.setItem(API_KEY_STORAGE, key)
  else localStorage.removeItem(API_KEY_STORAGE)
}

function authHeaders(): Record<string, string> {
  const key = getApiKey()
  return key ? { "X-API-Key": key } : {}
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

// ── Types (mirror the backend Pydantic models) ──────────────────────────────

export interface CatalogueTrack {
  track_id: string
  filename: string
  num_segments: number
  duration: number
  title: string
  artist: string
  isrc: string
  tags: string[]
}

export interface SegmentInfo {
  segment_id: string
  start_time: number
  end_time: number
  embedding_id: string
}

export interface TrackDetail extends CatalogueTrack {
  segments: SegmentInfo[]
}

export interface TrackMetadataUpdate {
  title?: string
  artist?: string
  isrc?: string
  tags?: string[]
}

export interface SegmentMatch {
  query_start: number
  query_end: number
  ref_start: number
  ref_end: number
  score: number
}

export interface TrackPosition {
  /** Track time where the clip begins; negative if the clip begins before the track */
  start: number
  /** Track seconds per clip second: above 1 means the clip was sped up */
  rate: number
  semitones: number
  /** Other start times where the track plays the same audio */
  repeats: number[]
}

export interface QueryMatch {
  track_id: string
  filename: string
  score: number
  similarity: number
  coverage: number
  hits: number
  segments: SegmentMatch[]
  match_strength: "strong" | "moderate" | "weak"
  /** How well the clip fits the track's own audio, at most 1; only for the top match */
  fit: number | null
  /** Only for the top match; null if the clip can't be placed exactly */
  position: TrackPosition | null
}

export interface QueryResponse {
  query_embedding: number[]
  matches: QueryMatch[]
  confidence_gap: number
  confidence_label: "high" | "medium" | "low"
  query_duration: number
  /** Lead over the best other track; negative if it trails, null if there is no other track */
  similarity_gap: number | null
}

/** Part of a section over which the track runs at one speed. */
export interface SteadyPart {
  query_start: number
  query_end: number
  ref_start: number
  rate: number
  fit: number
}

export interface MixSection {
  track_id: string
  filename: string
  query_start: number
  query_end: number
  ref_start: number
  ref_end: number
  rate: number
  semitones: number
  fit: number
  /** A song heard only faintly is judged by how long it lines up and how well the voice fits. */
  confidence_label: "high" | "medium" | "low"
  /** Missing from checks saved before there were any. */
  parts?: SteadyPart[]
}

/** Two songs that play at once. */
export interface MixLayer {
  track_ids: [string, string]
  query_start: number
  query_end: number
  /** The song that gives the beat, and the one whose singing is heard over it; null where that
   * isn't clear. */
  beat: string | null
  voice: string | null
}

export interface MixResponse {
  query_duration: number
  sections: MixSection[]
  /** Missing from checks saved before there were any. */
  layers?: MixLayer[]
  /** Seconds of the clip listened to so far. */
  heard: number
  done: boolean
  /** How loud the clip is along its length, 0 to 1. Only once the scan is done, and missing
   * from checks saved before there was one. */
  outline?: number[]
}

export interface DuplicateInfo {
  track_id: string
  filename: string
  title: string
  /** How well the new track's audio fits this one's, at most 1. */
  fit: number
}

export interface IngestResponse {
  message: string
  track_id: string
  num_segments: number
  duration_seconds: number
  duplicate_of: DuplicateInfo | null
}

export interface ExternalLink {
  type: string
  url: string
}

export interface SoundCloudSource {
  title: string
  artist: string
  permalink_url: string
}

export interface IdentifyCandidate {
  score: number
  title: string
  artist: string
  recording_id: string | null
  release: string | null
  isrc: string | null
  links: ExternalLink[]
}

export interface IdentifyResponse {
  source_type: string
  duration_seconds: number
  identified: boolean
  message: string
  soundcloud: SoundCloudSource | null
  candidates: IdentifyCandidate[]
}

export interface IdentifyStatus {
  acoustid_configured: boolean
  fpcalc_available: boolean
}

export interface Health {
  status: string
  /** Whether editing and deleting songs takes a key. */
  key_needed: boolean
  /** The port on which the server also answers over https. */
  secure_port?: number | null
}

// ── Endpoints ───────────────────────────────────────────────────────────────

export async function getHealth(): Promise<Health> {
  return handle(await fetch(`${API_BASE}/health`))
}

export async function getCatalogue(): Promise<CatalogueTrack[]> {
  return handle(await fetch(`${API_BASE}/catalogue`))
}

export async function getTrack(trackId: string): Promise<TrackDetail> {
  return handle(await fetch(`${API_BASE}/catalogue/${trackId}`))
}

/** The `duration` seconds of a track's audio from `start`, as WAV. */
export function getTrackAudioUrl(trackId: string, start: number, duration: number): string {
  return `${API_BASE}/catalogue/${trackId}/audio?start=${start}&duration=${duration}`
}

/** The whole stored file of a track. */
export function getTrackFileUrl(trackId: string): string {
  return `${API_BASE}/catalogue/${trackId}/audio`
}

export async function queryClip(file: File, signal?: AbortSignal): Promise<QueryResponse> {
  const form = new FormData()
  form.append("file", file)
  return handle(
    await fetch(`${API_BASE}/query`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
      signal,
    })
  )
}

/** The reply comes a line at a time: `onProgress` gets each one before the last. */
export async function queryMix(
  file: File,
  signal: AbortSignal,
  onProgress: (progress: MixResponse) => void
): Promise<MixResponse> {
  const form = new FormData()
  form.append("file", file)
  const res = await fetch(`${API_BASE}/query/mix`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
    signal,
  })
  if (!res.ok || !res.body) return handle(res)
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ""
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    const lines = (rest + value).split("\n")
    rest = lines.pop() ?? ""
    for (const line of lines) {
      const progress = JSON.parse(line) as MixResponse
      if (progress.done) return progress
      onProgress(progress)
    }
  }
  throw new Error("The scan stopped before it finished.")
}

export async function getIdentifyStatus(): Promise<IdentifyStatus> {
  return handle(await fetch(`${API_BASE}/identify/status`))
}

export async function identifySoundCloudUrl(url: string): Promise<IdentifyResponse> {
  const form = new FormData()
  form.append("soundcloud_url", url.trim())
  return handle(
    await fetch(`${API_BASE}/identify`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    })
  )
}

export async function identifyAudioFile(file: File): Promise<IdentifyResponse> {
  const form = new FormData()
  form.append("file", file)
  return handle(
    await fetch(`${API_BASE}/identify`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    })
  )
}

export async function ingestTrack(file: File): Promise<IngestResponse> {
  const form = new FormData()
  form.append("file", file)
  return handle(
    await fetch(`${API_BASE}/ingest-track`, {
      method: "POST",
      headers: authHeaders(),
      body: form,
    })
  )
}

export async function updateTrackMetadata(
  trackId: string,
  body: TrackMetadataUpdate
): Promise<TrackDetail> {
  return handle(
    await fetch(`${API_BASE}/catalogue/${trackId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(body),
    })
  )
}

export async function deleteTrack(
  trackId: string
): Promise<{ message: string; track_id: string; removed_embeddings: number }> {
  return handle(
    await fetch(`${API_BASE}/catalogue/${trackId}`, {
      method: "DELETE",
      headers: authHeaders(),
    })
  )
}

export async function resetCatalogue(): Promise<{ message: string }> {
  return handle(
    await fetch(`${API_BASE}/reset-catalogue`, {
      method: "POST",
      headers: authHeaders(),
    })
  )
}

/** Whether the server accepts a key. Throws if it didn't say. */
export async function verifyApiKey(apiKey: string): Promise<boolean> {
  const response = await fetch(`${API_BASE}/auth/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ api_key: apiKey }),
  })
  if (response.status === 401) return false
  if (response.status === 429) throw new Error("Too many tries. Wait 15 minutes, then try again.")
  await handle(response)
  return true
}
