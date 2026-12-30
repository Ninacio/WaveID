import { useLayoutEffect, useMemo, useRef, useState } from "react"
import { ChevronDown, Loader2, Play } from "lucide-react"
import { Link } from "react-router-dom"

import type { MixSection } from "@/lib/api"
import { coverageNotes, coverageOf, ofWhat, shareText, type Coverage } from "@/lib/coverage"
import { useMixScan } from "@/lib/mix-scan"
import { mixWords, pairsIn } from "@/lib/pairs"
import { sectionPart } from "@/lib/parts"
import { useSetPlayer } from "@/lib/set-player"
import { useSongNames } from "@/lib/songs"
import { isPlayingAt, sectionKeys } from "@/lib/tracklist"
import { formatTime } from "@/lib/verdict"
import { Print } from "@/components/lab/print"
import { ComparePlayer, type Playing } from "@/components/query/compare-player"
import { SetTimeline } from "@/components/query/set-timeline"
import { TracklistExport } from "@/components/query/tracklist-export"
import { ScoreButton } from "@/components/sets/score-button"
import { ConfidenceBadge } from "@/components/common/confidence-badge"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const NONE: MixSection[] = []

/** Scanning a clip this long takes a noticeable time. */
const LONG_SECONDS = 300

const TONE = { high: "text-signal", medium: "text-accent", low: "text-foreground/70" }

/** The same song in the same place, though the scan may since have moved its ends. */
function isSame(a: MixSection, b: MixSection) {
  return a.track_id === b.track_id && a.query_start < b.query_end && b.query_start < a.query_end
}

function SongCompare({
  file,
  section,
  playing,
}: {
  file: File
  section: MixSection
  playing: Playing
}) {
  const part = useMemo(() => sectionPart(section), [section])
  return (
    <ComparePlayer
      file={file}
      part={part}
      placed
      tone={TONE[section.confidence_label]}
      playing={playing}
      className="col-span-full pt-3 pb-2"
    />
  )
}

/** How much of the clip is known, and how much isn't. */
function Total({ coverage }: { coverage: Coverage }) {
  const { identified, unidentified } = coverage
  return (
    <div className="mt-5">
      <p className="flex flex-wrap gap-x-6 gap-y-1 text-lg font-semibold tabular-nums">
        <span>
          {identified}% {ofWhat(coverage)} identified
        </span>
        <span className="text-muted-foreground">{unidentified}% unidentified</span>
      </p>
      <p className="mt-1 max-w-prose text-sm text-muted-foreground">
        {coverageNotes(coverage).join(" ")}
      </p>
    </div>
  )
}

export function MixSongs({
  scan,
  duration,
  file,
  playing,
  compareFirst,
  onRescan,
  onArrive,
}: {
  scan: ReturnType<typeof useMixScan>
  /** Of the clip, in seconds. */
  duration: number
  file: File
  playing: Playing
  /** Opens the first song's comparison once the scan is done. */
  compareFirst: boolean
  /** Scans the clip again, for a scan that was stopped early. */
  onRescan?: () => void
  /** Gets the places of a song the scan has just turned up, before they are seen: its block
   * on the timeline and the figure in its row. */
  onArrive?: (id: string, block: HTMLElement | null, figure: HTMLElement | null) => void
}) {
  const nameSong = useSongNames()
  const mix = scan.data ?? scan.progress
  const sections = mix?.sections ?? NONE
  const pairs = useMemo(() => (mix ? pairsIn(mix) : []), [mix])
  // Not while the scan goes on, when every figure would keep changing.
  const coverage = useMemo(() => coverageOf(scan.data), [scan.data])
  const keys = useMemo(() => sectionKeys(sections), [sections])
  const list = useRef<HTMLElement>(null)
  // Whatever is there at the start was found before.
  const known = useRef(sections)
  useLayoutEffect(() => {
    const before = known.current
    known.current = sections
    const place = (kind: string, s: MixSection) =>
      list.current?.querySelector<HTMLElement>(`[data-${kind}="${keys.get(s)}"]`) ?? null
    for (const s of sections) {
      if (before.some((b) => isSame(s, b))) continue
      onArrive?.(s.track_id, place("block", s), place("row", s)?.querySelector("canvas") ?? null)
    }
  }, [sections, keys, onArrive])
  const player = useSetPlayer(file, playing)
  const canPlay = file.size > 0 && !player.failed
  // As it was when opened, so that a scan still going doesn't reload the sound at every step.
  const [chosen, setChosen] = useState<MixSection | null>()
  const compared = chosen === undefined && compareFirst ? sections[0] : chosen
  const opened = compared && sections.find((s) => isSame(s, compared))

  return (
    <section ref={list} className="mb-8 rounded-xl bg-card p-5 sm:p-7" aria-live="polite">
      <h2 className="text-xl font-semibold">Songs in this clip</h2>
      {scan.isPending && (
        <p className="mt-2 flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
          {scan.progress?.heard
            ? `Listened to ${formatTime(scan.progress.heard)} of ${formatTime(scan.progress.query_duration)}.`
            : "Listening through the clip."}
          {duration >= LONG_SECONDS && " A long set can take a while, so keep this page open."}
        </p>
      )}
      {scan.data && !scan.data.done && (
        <p className="mt-2 flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
          {scan.data.heard
            ? `The scan was stopped at ${formatTime(scan.data.heard)} of ${formatTime(scan.data.query_duration)}, so there may be more.`
            : "This clip hasn't been checked part by part."}
          {onRescan && (
            <Button variant="link" size="sm" className="px-0" onClick={onRescan}>
              {scan.data.heard ? "Scan again" : "Check it now"}
            </Button>
          )}
        </p>
      )}
      {scan.isPending && sections.length === 0 ? null : scan.error ? (
        <p className="mt-2 flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
          Couldn&apos;t scan the clip: {scan.error.message}
          <Button variant="link" size="sm" onClick={() => scan.refetch()}>
            Try again
          </Button>
        </p>
      ) : sections.length === 0 ? (
        scan.data?.done && (
          <p className="mt-2 text-sm text-muted-foreground">
            No part of the clip fits a track in your catalogue.
          </p>
        )
      ) : (
        <>
          {mix && mix.query_duration > 0 && (
            <SetTimeline mix={mix} player={player} playable={file.size > 0}>
              {scan.data && <TracklistExport filename={file.name} mix={scan.data} />}
              {scan.data?.done && <ScoreButton filename={file.name} mix={scan.data} />}
            </SetTimeline>
          )}
          {coverage && <Total coverage={coverage} />}
          <ol className="mt-3 divide-y divide-border">
            {sections.map((s) => {
              const { name, artist } = nameSong(s.track_id, s.filename)
              const sounding = player.playing && isPlayingAt(s, player.time)
              const share = shareText(coverage, s.track_id)
              const times = `${formatTime(s.query_start)} to ${formatTime(s.query_end)}`
              return (
                <li
                  key={keys.get(s)}
                  data-row={keys.get(s)}
                  aria-current={sounding || undefined}
                  className="transition-colors aria-[current]:bg-secondary/60 grid grid-cols-[2.75rem_minmax(0,1fr)] items-center gap-x-4 gap-y-1.5 py-3 text-sm sm:grid-cols-[2.75rem_minmax(0,1fr)_9rem_9rem_auto]"
                >
                  <Print id={s.track_id} className="w-11" />
                  <span className="min-w-0">
                    <Link
                      to={`/catalogue/${s.track_id}`}
                      className="block truncate text-base font-semibold underline-offset-4 hover:underline"
                    >
                      {name}
                    </Link>
                    <span className="block text-muted-foreground">
                      {artist ? `${artist}, from` : "From"} {formatTime(s.ref_start)} in the track
                    </span>
                    {/* Said once, with the song that comes in second. */}
                    {pairs
                      .filter(({ songs }) => songs[1] === s)
                      .map((pair) => (
                        <span key={pair.songs[0].track_id} className="mt-0.5 block font-medium">
                          {mixWords(pair, (song) => nameSong(song.track_id, song.filename).name)}
                        </span>
                      ))}
                  </span>
                  <span className="col-start-2 tabular-nums sm:col-start-3">
                    {canPlay ? (
                      <Button
                        variant="ghost"
                        size="sm"
                        className="-ml-3 font-normal"
                        aria-label={`Play your clip from ${name}, ${times}`}
                        onClick={() => void player.play(s.query_start)}
                      >
                        <Play className="size-3.5 fill-current" />
                        {times}
                      </Button>
                    ) : (
                      <span className="block">{times}</span>
                    )}
                    {share && <span className="block font-medium">{share}</span>}
                  </span>
                  <span className="col-start-2 justify-self-start sm:col-start-4">
                    <ConfidenceBadge label={s.confidence_label} />
                  </span>
                  <Button
                    variant="outline"
                    size="sm"
                    className="col-start-2 justify-self-start sm:col-start-5"
                    aria-expanded={s === opened}
                    aria-label={`Compare your clip with ${name}`}
                    onClick={() => setChosen(s === opened ? null : s)}
                  >
                    Compare
                    <ChevronDown
                      className={cn("transition-transform", s === opened && "rotate-180")}
                    />
                  </Button>
                  {s === opened && compared && (
                    <SongCompare file={file} section={scan.data ? s : compared} playing={playing} />
                  )}
                </li>
              )
            })}
          </ol>
        </>
      )}
    </section>
  )
}
