import { useCallback, useEffect, useMemo, useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import { Globe, Library, Loader2, Volume2, VolumeX } from "lucide-react"
import { Link, useSearchParams } from "react-router-dom"
import { toast } from "sonner"

import {
  getIdentifyStatus,
  identifyAudioFile,
  identifySoundCloudUrl,
  queryClip,
  type IdentifyResponse,
  type MixResponse,
  type QueryResponse,
} from "@/lib/api"
import { keepSound, wantsSound } from "@/lib/listen-along"
import { clearPendingClip, pendingClip } from "@/lib/pending-clip"
import { keepMix, keepResult, loadHistory, type QueryHistoryEntry } from "@/lib/query-history"
import { readCheck } from "@/lib/saved-checks"
import { needsScan } from "@/lib/scan-length"
import { newId } from "@/lib/utils"
import { FileDropzone } from "@/components/common/file-dropzone"
import { PageHeader } from "@/components/common/page-header"
import { WaveformPlayer } from "@/components/common/waveform-player"
import { Segmented } from "@/components/lab/segmented"
import { IdentifyResults } from "@/components/query/identify-results"
import { RecentChecks } from "@/components/query/recent-checks"
import { VerdictView } from "@/components/query/verdict-view"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Skeleton } from "@/components/ui/skeleton"

type Mode = "global" | "catalogue"

export function QueryPage() {
  const [mode, setMode] = useState<Mode>("catalogue")
  const [file, setFile] = useState<File | null>(null)
  const [playing, setPlaying] = useState(false)
  const [sound, setSound] = useState(wantsSound)
  const [soundcloudUrl, setSoundcloudUrl] = useState("")
  const [globalFile, setGlobalFile] = useState<File | null>(null)
  // Keep the clip with its result: the picker may already hold another one.
  const [result, setResult] = useState<{ id: string; data: QueryResponse; file: File } | null>(null)
  const [globalResult, setGlobalResult] = useState<IdentifyResponse | null>(null)

  const { data: status } = useQuery({
    queryKey: ["identify-status"],
    queryFn: getIdentifyStatus,
  })

  // Every check has its own address, so Back, a refresh and the list can all return to it.
  const [params, setParams] = useSearchParams()
  const openId = params.get("check")
  const [history, setHistory] = useState<QueryHistoryEntry[]>(loadHistory)
  // Leaving a check brings back the list, with what it has found since. From then on it is
  // opened from what was saved, so that its scan doesn't start over by itself.
  const [listedFor, setListedFor] = useState(openId)
  if (listedFor !== openId) {
    setListedFor(openId)
    setHistory(loadHistory())
    // A check that came with its answer may have it before its address.
    if (result?.id !== openId) setResult(null)
  }

  const catalogueMutation = useMutation({
    // What was heard through the microphone may come with its answer.
    mutationFn: async ({ clip, known }: { id: string; clip: File; known?: QueryResponse }) =>
      known ?? queryClip(clip),
    onSuccess: (data, { id, clip }) => {
      setResult({ id, data, file: clip })
      void keepResult(id, clip, data)
    },
    onError: (err: Error) => toast.error(err.message),
  })

  // A clip dropped on another page is checked as soon as this one opens.
  const { mutate } = catalogueMutation
  const check = useCallback(
    (clip: File, known?: QueryResponse, replace = false) => {
      const id = newId()
      setParams({ check: id }, { replace })
      mutate(
        { id, clip, known },
        {
          // Back to the picker, unless the page has moved on to something else.
          onError: () => {
            const now = new URLSearchParams(window.location.search).get("check")
            if (now === id) setParams({}, { replace: true })
          },
        }
      )
    },
    [mutate, setParams]
  )
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const pending = pendingClip()
      if (!pending) return
      clearPendingClip()
      const { clip, result } = pending
      setFile(clip)
      // Back then returns to the page it was dropped on.
      check(clip, result, true)
    })
    return () => window.clearTimeout(timer)
  }, [check])

  const onGlobal = {
    onSuccess: (data: IdentifyResponse) => {
      setGlobalResult(data)
      if (data.identified) toast.success("Found it in the global databases.")
      else toast.info(data.message)
    },
    onError: (err: Error) => toast.error(err.message),
  }
  const linkMutation = useMutation({ mutationFn: identifySoundCloudUrl, ...onGlobal })
  const uploadMutation = useMutation({ mutationFn: identifyAudioFile, ...onGlobal })
  const globalPending = linkMutation.isPending || uploadMutation.isPending
  const uploadsReady = status?.acoustid_configured && status?.fpcalc_available

  const running = catalogueMutation.isPending ? catalogueMutation.variables : null
  const checking = running?.id === openId ? running : null
  const live = !checking && result?.id === openId ? result : null
  const past = useQuery({
    queryKey: ["saved-check", openId],
    queryFn: () => readCheck(openId!, loadHistory().find((e) => e.id === openId)?.clip),
    enabled: !!openId && !checking && !live,
    staleTime: 0,
    gcTime: 0,
    retry: false,
    networkMode: "always",
  })
  const [rescanned, setRescanned] = useState<string | null>(null)
  const old = useMemo(() => {
    if (!past.data || !openId) return null
    const { result: data, mix, file: kept } = past.data
    const entry = loadHistory().find((e) => e.id === openId)
    const stopped = { query_duration: data.query_duration, sections: [], heard: 0, done: false }
    return {
      id: openId,
      data,
      file: kept ?? new File([], entry?.filename ?? "Clip"),
      mix: mix ?? (needsScan(data.query_duration, data.confidence_label) ? stopped : undefined),
    }
  }, [past.data, openId])
  const shown = live ?? old
  const when = useMemo(
    () => (shown ? loadHistory().find((e) => e.id === shown.id)?.timestamp : undefined),
    [shown]
  )

  const keepScan = useCallback((mix: MixResponse) => openId && keepMix(openId, mix), [openId])

  const copyResult = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text)
      toast.success("Result copied.")
    } catch {
      toast.error("Your browser blocked copying.")
    }
  }

  // One view from the first note to the verdict, so the avatar stays where it is.
  const clip = checking?.clip ?? shown?.file
  if (mode === "catalogue" && openId && clip) {
    const saved = !live && old && rescanned !== openId ? old.mix : undefined
    return (
      <VerdictView
        // Starts afresh for another check, or when a scan is repeated.
        key={rescanned === openId ? `${openId} again` : openId}
        result={checking ? null : (shown?.data ?? null)}
        file={clip}
        saved={saved}
        when={when}
        fresh={!old || rescanned === openId}
        onScan={keepScan}
        onRescan={() => setRescanned(openId)}
        onReset={() => {
          setParams({})
          setFile(null)
          setSound(wantsSound())
        }}
        onCopy={copyResult}
        onSearchGlobal={() => {
          setGlobalFile(clip.size ? clip : null)
          setGlobalResult(null)
          setMode("global")
        }}
      />
    )
  }

  if (mode === "catalogue" && openId && past.isPending) return null

  return (
    <div className="space-y-8">
      {openId && mode === "catalogue" && (
        <p role="status" className="rounded-xl bg-secondary p-5">
          The results of that check aren&apos;t in this browser. Check the clip again to see them.
        </p>
      )}
      <PageHeader
        title="What's playing?"
        description={
          mode === "global"
            ? "Look a whole track up in public music databases."
            : "Find every song from your catalogue in a clip or a whole DJ set, even ones that were sped up, re-pitched or talked over."
        }
        actions={
          <Segmented
            label="Where to look"
            value={mode}
            onChange={setMode}
            options={[
              {
                value: "catalogue",
                label: (
                  <>
                    <Library /> My catalogue
                  </>
                ),
              },
              {
                value: "global",
                label: (
                  <>
                    <Globe /> Global databases
                  </>
                ),
              },
            ]}
          />
        }
      />

      {mode === "catalogue" ? (
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)] lg:gap-12">
          <div className="space-y-4">
            <FileDropzone
              file={file}
              onFile={setFile}
              onHeard={(clip, result) => {
                setFile(clip)
                check(clip, result)
              }}
              playing={playing}
              className="min-h-104"
            />
            {file && (
              <>
                <WaveformPlayer file={file} onPlaying={setPlaying} />
                <div className="flex gap-2.5">
                  <Button size="lg" className="flex-1" onClick={() => check(file)}>
                    Find songs
                  </Button>
                  <Button
                    size="lg"
                    variant={sound ? "secondary" : "outline"}
                    aria-pressed={sound}
                    onClick={() => {
                      keepSound(!sound)
                      setSound(!sound)
                    }}
                  >
                    {sound ? <Volume2 /> : <VolumeX />}
                    {sound ? "Sound on" : "Sound off"}
                  </Button>
                </div>
              </>
            )}
          </div>
          <div className="space-y-8">
            <RecentChecks
              history={history}
              limit={7}
              clearable
              onChange={() => setHistory(loadHistory())}
            />
            <p className="text-sm text-muted-foreground">
              Know what was really played in a set?{" "}
              <Link
                to="/sets"
                className="font-medium text-foreground underline underline-offset-4 hover:no-underline"
              >
                Score WaveID against the tracklist
              </Link>
            </p>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-10 lg:grid-cols-2 lg:gap-12">
          <div className="space-y-10">
            <form
              className="space-y-3"
              onSubmit={(event) => {
                event.preventDefault()
                linkMutation.mutate(soundcloudUrl)
              }}
            >
              <Label htmlFor="sc-url" className="text-xl font-semibold">
                SoundCloud link
              </Label>
              <p className="text-muted-foreground">
                Matched by title and artist, not by its audio.
              </p>
              <div className="flex gap-2">
                <Input
                  id="sc-url"
                  type="url"
                  placeholder="https://soundcloud.com/artist/track"
                  value={soundcloudUrl}
                  onChange={(event) => setSoundcloudUrl(event.target.value)}
                  disabled={globalPending}
                />
                <Button type="submit" disabled={!soundcloudUrl.trim() || globalPending}>
                  {linkMutation.isPending && <Loader2 className="animate-spin" />}
                  Look it up
                </Button>
              </div>
            </form>

            <section className="space-y-3">
              <h2 className="text-xl font-semibold">Whole track</h2>
              <p className="text-muted-foreground">
                Upload it from its start. Short clips rarely match here.
              </p>
              {status && !uploadsReady ? (
                <div className="rounded-xl bg-secondary p-5">
                  <p className="font-semibold">Uploads need setting up on the server first</p>
                  <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-muted-foreground">
                    {!status.acoustid_configured && (
                      <li>
                        Set WAVEID_ACOUSTID_API_KEY in waveid_platform/.env. Keys are free at
                        acoustid.org.
                      </li>
                    )}
                    {!status.fpcalc_available && (
                      <li>Install Chromaprint and set FPCALC in the same file.</li>
                    )}
                  </ul>
                </div>
              ) : (
                <>
                  <FileDropzone
                    title="Drop a whole track here"
                    hint="WAV, MP3, M4A or AU, up to 150 MB"
                    file={globalFile}
                    onFile={setGlobalFile}
                    disabled={globalPending}
                    playing={playing}
                  />
                  {globalFile && (
                    <>
                      <WaveformPlayer file={globalFile} onPlaying={setPlaying} />
                      <Button
                        className="w-full"
                        size="lg"
                        disabled={globalPending || !uploadsReady}
                        onClick={() => uploadMutation.mutate(globalFile)}
                      >
                        {uploadMutation.isPending && <Loader2 className="animate-spin" />}
                        Look it up
                      </Button>
                    </>
                  )}
                </>
              )}
            </section>
          </div>

          <section aria-label="Results" className="rounded-xl bg-card p-5 sm:p-7">
            <h2 className="text-xl font-semibold">Results</h2>
            <div className="mt-3">
              {globalPending ? (
                <div className="space-y-3">
                  <Skeleton className="h-24 w-full" />
                  <Skeleton className="h-24 w-full" />
                </div>
              ) : globalResult ? (
                <IdentifyResults result={globalResult} />
              ) : (
                <p className="text-muted-foreground">
                  Matches from AcoustID and MusicBrainz appear here, with links to listen.
                </p>
              )}
            </div>
          </section>
        </div>
      )}
    </div>
  )
}
