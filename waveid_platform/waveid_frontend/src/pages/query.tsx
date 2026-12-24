import { useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import {
  Radar,
  Loader2,
  SearchX,
  Copy,
  History,
  Trash2,
  Link2,
  Library,
  Globe,
  AlertTriangle,
} from "lucide-react"
import { motion, AnimatePresence } from "framer-motion"
import { toast } from "sonner"

import {
  queryClip,
  getIdentifyStatus,
  identifySoundCloudUrl,
  identifyAudioFile,
  type QueryResponse,
  type IdentifyResponse,
} from "@/lib/api"
import {
  addHistoryEntry,
  clearHistory,
  loadHistory,
  type QueryHistoryEntry,
} from "@/lib/query-history"
import { PageHeader } from "@/components/common/page-header"
import { FileDropzone } from "@/components/common/file-dropzone"
import { WaveformPlayer } from "@/components/common/waveform-player"
import { MatchCard } from "@/components/query/match-card"
import { IdentifyResults } from "@/components/query/identify-results"
import { ConfidenceBadge } from "@/components/common/confidence-badge"
import { EmptyState } from "@/components/common/empty-state"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"

type Mode = "global" | "catalogue"

function timeAgo(ts: number): string {
  const diff = Date.now() - ts
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return "just now"
  if (mins < 60) return `${mins}m ago`
  const hours = Math.floor(mins / 60)
  if (hours < 24) return `${hours}h ago`
  return new Date(ts).toLocaleDateString()
}

export function QueryPage() {
  const [mode, setMode] = useState<Mode>("global")
  const [file, setFile] = useState<File | null>(null)
  const [soundcloudUrl, setSoundcloudUrl] = useState("")
  const [globalFile, setGlobalFile] = useState<File | null>(null)
  const [result, setResult] = useState<QueryResponse | null>(null)
  const [globalResult, setGlobalResult] = useState<IdentifyResponse | null>(null)
  const [history, setHistory] = useState<QueryHistoryEntry[]>(loadHistory)

  const statusQuery = useQuery({
    queryKey: ["identify-status"],
    queryFn: getIdentifyStatus,
  })

  const catalogueMutation = useMutation({
    mutationFn: (f: File) => queryClip(f),
    onSuccess: (data, f) => {
      setResult(data)
      setHistory(addHistoryEntry(f.name, data))
      if (data.matches.length === 0) {
        toast.info("No matching tracks found in the catalogue.")
      } else {
        toast.success(`Found ${data.matches.length} candidate match(es).`)
      }
    },
    onError: (err: Error) => toast.error(err.message),
  })

  const scMutation = useMutation({
    mutationFn: (url: string) => identifySoundCloudUrl(url),
    onSuccess: (data) => {
      setGlobalResult(data)
      if (data.identified) toast.success("Match found in global databases.")
      else toast.info(data.message)
    },
    onError: (err: Error) => toast.error(err.message),
  })

  const globalFileMutation = useMutation({
    mutationFn: (f: File) => identifyAudioFile(f),
    onSuccess: (data) => {
      setGlobalResult(data)
      if (data.identified) toast.success("Match found in global databases.")
      else toast.info(data.message)
    },
    onError: (err: Error) => toast.error(err.message),
  })

  const globalPending =
    scMutation.isPending || globalFileMutation.isPending

  const copyResult = async () => {
    if (!result) return
    try {
      await navigator.clipboard.writeText(JSON.stringify(result, null, 2))
      toast.success("Result copied to clipboard.")
    } catch {
      toast.error("Could not copy to clipboard.")
    }
  }

  const status = statusQuery.data
  const globalReady =
    status?.acoustid_configured && status?.fpcalc_available

  return (
    <div className="space-y-6">
      <PageHeader
        title="Identify audio"
        description={
          mode === "global"
            ? "Paste a SoundCloud link or upload a clip to find the original recording via global music databases."
            : "Upload a clip to match it against tracks in your reference catalogue."
        }
      />

      <div className="flex gap-2">
        <Button
          variant={mode === "global" ? "default" : "outline"}
          size="sm"
          onClick={() => setMode("global")}
        >
          <Globe className="h-4 w-4" />
          Find original
        </Button>
        <Button
          variant={mode === "catalogue" ? "default" : "outline"}
          size="sm"
          onClick={() => setMode("catalogue")}
        >
          <Library className="h-4 w-4" />
          Match catalogue
        </Button>
      </div>

      {mode === "global" ? (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
          <div className="space-y-6">
            {status && !globalReady && (
              <Card className="border-accent/40 bg-accent/10">
                <CardContent className="flex gap-3 pt-6 text-sm">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-accent" />
                  <div className="space-y-1">
                    <p className="font-medium">Global identification needs server setup</p>
                    <ul className="list-inside list-disc text-muted-foreground">
                      {!status.acoustid_configured && (
                        <li>Set WAVEID_ACOUSTID_API_KEY on the backend (free at acoustid.org)</li>
                      )}
                      {!status.fpcalc_available && (
                        <li>Install Chromaprint fpcalc and set FPCALC in the server environment</li>
                      )}
                      {!status.soundcloud_configured && (
                        <li>
                          Optional: WAVEID_SOUNDCLOUD_CLIENT_ID and _SECRET for SoundCloud URLs
                        </li>
                      )}
                    </ul>
                  </div>
                </CardContent>
              </Card>
            )}

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Link2 className="h-4 w-4" />
                  SoundCloud link
                </CardTitle>
                <CardDescription>
                  Paste a public SoundCloud track URL. Audio is fingerprinted in-session only.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2">
                  <Label htmlFor="sc-url">Track URL</Label>
                  <Input
                    id="sc-url"
                    placeholder="https://soundcloud.com/artist/track"
                    value={soundcloudUrl}
                    onChange={(e) => setSoundcloudUrl(e.target.value)}
                    disabled={globalPending}
                  />
                </div>
                <Button
                  className="w-full"
                  disabled={!soundcloudUrl.trim() || globalPending || !globalReady}
                  onClick={() => scMutation.mutate(soundcloudUrl)}
                >
                  {scMutation.isPending ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Identifying…
                    </>
                  ) : (
                    <>
                      <Radar className="h-4 w-4" />
                      Identify from link
                    </>
                  )}
                </Button>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Or upload a clip</CardTitle>
                <CardDescription>
                  Phone recording, DJ rip, or distorted snippet — WAV, MP3, or AU.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <FileDropzone
                  file={globalFile}
                  onFile={setGlobalFile}
                  disabled={globalPending}
                />
                {globalFile && <WaveformPlayer file={globalFile} />}
                <Button
                  className="w-full"
                  variant="secondary"
                  disabled={!globalFile || globalPending || !globalReady}
                  onClick={() => globalFile && globalFileMutation.mutate(globalFile)}
                >
                  {globalFileMutation.isPending ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Identifying…
                    </>
                  ) : (
                    <>
                      <Radar className="h-4 w-4" />
                      Identify upload
                    </>
                  )}
                </Button>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Results</CardTitle>
              <CardDescription>Matches from AcoustID and MusicBrainz.</CardDescription>
            </CardHeader>
            <CardContent>
              {globalPending ? (
                <div className="space-y-3">
                  {Array.from({ length: 2 }).map((_, i) => (
                    <Skeleton key={i} className="h-28 w-full" />
                  ))}
                </div>
              ) : !globalResult ? (
                <EmptyState
                  icon={Globe}
                  title="No results yet"
                  description="Paste a SoundCloud link or upload a clip to search global music databases for the original recording."
                />
              ) : (
                <IdentifyResults result={globalResult} />
              )}
            </CardContent>
          </Card>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
          <div className="space-y-6">
            <Card className="h-fit">
              <CardHeader>
                <CardTitle>Query clip</CardTitle>
                <CardDescription>
                  WAV, MP3, or AU. Works even on pitch-shifted or time-stretched audio.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <FileDropzone
                  file={file}
                  onFile={setFile}
                  disabled={catalogueMutation.isPending}
                />
                {file && <WaveformPlayer file={file} />}
                <Button
                  className="w-full"
                  disabled={!file || catalogueMutation.isPending}
                  onClick={() => file && catalogueMutation.mutate(file)}
                >
                  {catalogueMutation.isPending ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Matching…
                    </>
                  ) : (
                    <>
                      <Library className="h-4 w-4" />
                      Match catalogue
                    </>
                  )}
                </Button>
              </CardContent>
            </Card>

            {history.length > 0 && (
              <Card>
                <CardHeader className="flex-row items-center justify-between">
                  <CardTitle className="flex items-center gap-2 text-base">
                    <History className="h-4 w-4" />
                    Recent queries
                  </CardTitle>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      clearHistory()
                      setHistory([])
                    }}
                  >
                    <Trash2 className="h-4 w-4" />
                    Clear
                  </Button>
                </CardHeader>
                <CardContent>
                  <ul className="divide-y divide-border">
                    {history.map((h) => (
                      <li
                        key={h.id}
                        className="flex items-center justify-between gap-3 py-2.5 text-sm"
                      >
                        <div className="min-w-0">
                          <div className="truncate font-medium">{h.filename}</div>
                          <div className="text-xs text-muted-foreground">
                            {h.topMatch
                              ? `→ ${h.topMatch.filename} (${(h.topMatch.score * 100).toFixed(0)}%)`
                              : "No match"}{" "}
                            · {timeAgo(h.timestamp)}
                          </div>
                        </div>
                        <ConfidenceBadge label={h.confidenceLabel} />
                      </li>
                    ))}
                  </ul>
                </CardContent>
              </Card>
            )}
          </div>

          <Card>
            <CardHeader className="flex-row items-center justify-between">
              <div>
                <CardTitle>Matches</CardTitle>
                <CardDescription>Ranked by confidence against your catalogue.</CardDescription>
              </div>
              <div className="flex items-center gap-2">
                {result && result.matches.length > 0 && (
                  <>
                    <ConfidenceBadge label={result.confidence_label} />
                    <Button variant="ghost" size="icon" onClick={copyResult}>
                      <Copy className="h-4 w-4" />
                      <span className="sr-only">Copy result JSON</span>
                    </Button>
                  </>
                )}
              </div>
            </CardHeader>
            <CardContent>
              {catalogueMutation.isPending ? (
                <div className="space-y-3">
                  {Array.from({ length: 3 }).map((_, i) => (
                    <Skeleton key={i} className="h-28 w-full" />
                  ))}
                </div>
              ) : !result ? (
                <EmptyState
                  icon={Radar}
                  title="No results yet"
                  description="Upload a clip and match it against ingested reference tracks."
                />
              ) : result.matches.length === 0 ? (
                <EmptyState
                  icon={SearchX}
                  title="No matches found"
                  description="The clip didn't match any reference track. Ingest the source track first, or try Find original for global lookup."
                />
              ) : (
                <AnimatePresence mode="wait">
                  <motion.div
                    key={result.matches.map((m) => m.track_id).join(",")}
                    className="space-y-3"
                    initial="hidden"
                    animate="visible"
                    variants={{ hidden: {}, visible: { transition: { staggerChildren: 0.08 } } }}
                  >
                    {result.confidence_label === "low" && result.matches.length > 0 && (
                      <motion.div
                        variants={{
                          hidden: { opacity: 0, y: 8 },
                          visible: { opacity: 1, y: 0, transition: { duration: 0.25 } },
                        }}
                        className={cn(
                          "rounded-lg border border-accent/30 bg-accent/10 px-3 py-2.5 text-xs text-foreground/90"
                        )}
                      >
                        {result.matches.length > 1
                          ? "This is the closest track, but the matched moments don't line up well enough to be sure."
                          : "Only one track came close, and the matched moments don't line up well enough to be sure."}{" "}
                        Use the players below to check whether it&apos;s the same song.
                      </motion.div>
                    )}
                    {result.matches.map((m, i) => (
                      <motion.div
                        key={m.track_id}
                        variants={{
                          hidden: { opacity: 0, y: 16 },
                          visible: { opacity: 1, y: 0, transition: { duration: 0.28, ease: "easeOut" } },
                        }}
                      >
                        <MatchCard
                          match={m}
                          rank={i}
                          queryDuration={result.query_duration}
                          queryFile={file}
                        />
                      </motion.div>
                    ))}
                  </motion.div>
                </AnimatePresence>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
