import { useEffect, useRef } from "react"
import { Copy, Globe } from "lucide-react"
import { Link } from "react-router-dom"

import type { QueryResponse } from "@/lib/api"
import { headline, reasons, startTimes } from "@/lib/verdict"
import { ComparePlayer } from "@/components/query/compare-player"
import { MixSongs } from "@/components/query/mix-songs"
import { useMixScan } from "@/lib/mix-scan"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const LEVEL = {
  high: { bars: 3, label: "High confidence", tone: "text-primary", legend: "Green" },
  medium: { bars: 2, label: "Medium confidence", tone: "text-accent", legend: "Amber" },
  low: { bars: 1, label: "Low confidence", tone: "text-muted-foreground", legend: "Highlighted" },
}

export function VerdictView({
  result,
  file,
  onReset,
  onCopy,
  onSearchGlobal,
}: {
  result: QueryResponse
  file: File
  onReset: () => void
  onCopy: () => void
  onSearchGlobal: () => void
}) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    window.scrollTo({ top: 0 })
    heading.current?.focus({ preventScroll: true })
  }, [result])

  const [top, ...others] = result.matches
  const scan = useMixScan(file, result.query_duration)
  // A clip holding several songs has no single verdict: the list is the answer.
  const songs = new Set(scan.data?.sections.map((s) => s.track_id)).size
  const isMix = songs >= 2
  // Until the scan ends, a weak verdict on the whole clip would only mislead.
  const listening = scan.isFetching && !scan.data && result.confidence_label !== "high"
  const noVerdict = isMix || listening
  const level = LEVEL[result.confidence_label] ?? LEVEL.low
  const times = top ? startTimes(top) : []
  const where = times.length > 0 && (
    <span className="font-medium text-foreground">
      {new Intl.ListFormat("en").format(times)}
    </span>
  )
  const track = top && (
    <Link
      to={`/catalogue/${top.track_id}`}
      className="font-medium break-words text-foreground underline-offset-4 hover:underline"
    >
      {top.filename}
    </Link>
  )

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-border pb-4">
        <span className="min-w-0 truncate text-sm">{file.name}</span>
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="sm" onClick={onCopy}>
            <Copy />
            Copy result
          </Button>
          <Button variant="link" size="sm" onClick={onReset}>
            Check another clip
          </Button>
        </div>
      </div>

      <div className="space-y-3 pt-8 pb-8 sm:pt-11">
        {top && !noVerdict && (
          <div className={cn("flex items-center gap-2.5 font-medium", level.tone)}>
            <span className="flex gap-[3px]" aria-hidden="true">
              {[1, 2, 3].map((bar) => (
                <span
                  key={bar}
                  className={cn("h-1.5 w-4", bar <= level.bars ? "bg-current" : "bg-border")}
                />
              ))}
            </span>
            {level.label}
          </div>
        )}
        <h1
          ref={heading}
          tabIndex={-1}
          className="text-4xl leading-[1.05] font-semibold tracking-tight text-balance outline-none sm:text-6xl"
        >
          {isMix
            ? `${songs} songs found`
            : listening
              ? "Listening for songs"
              : top
              ? headline(result.confidence_label)
              : "No match found"}
        </h1>
        <p className="max-w-[65ch] text-lg text-muted-foreground">
          {isMix ? (
            "Your clip holds parts of several tracks in your catalogue, listed in the order you hear them."
          ) : listening ? (
            "The clip as a whole doesn't settle on one track, so it's being checked part by part."
          ) : !top ? (
            "Nothing in your catalogue resembles this clip. Add the original track to the catalogue, or search global databases."
          ) : result.confidence_label === "high" ? (
            <>
              Your clip matches {track}
              {where && (times.length > 1 ? ", which plays this part at " : ", starting at ")}
              {where}.
            </>
          ) : result.confidence_label === "medium" ? (
            <>
              The closest track is {track}.{where && " Your clip fits best at "}
              {where}
              {where && "."} Listen to both before you decide.
            </>
          ) : (
            <>The closest track is {track}, but there isn&apos;t enough to say it&apos;s the same song.</>
          )}
        </p>
        {!noVerdict && (!top || result.confidence_label === "low") && (
          <Button variant="outline" className="mt-2" onClick={onSearchGlobal}>
            <Globe />
            Search global databases
          </Button>
        )}
      </div>

      {scan.fetchStatus !== "idle" || scan.data || scan.isError ? <MixSongs scan={scan} /> : null}

      {top && !noVerdict && (
        <>
          <ComparePlayer file={file} match={top} tone={level.tone} legend={level.legend} />
          <dl className="grid gap-x-9 gap-y-5 pt-7 sm:grid-cols-3">
            {reasons(result, top).map(({ title, detail }) => (
              <div key={title}>
                <dt className="text-[17px] font-medium">{title}</dt>
                <dd className="text-[15px] text-muted-foreground">{detail}</dd>
              </div>
            ))}
          </dl>
        </>
      )}

      {others.length > 0 && !noVerdict && (
        <section className="mt-9 border-t border-border pt-5">
          <h2 className="text-sm font-medium">Next closest tracks</h2>
          <ul className="mt-2 divide-y divide-border">
            {others.map((match) => (
              <li key={match.track_id} className="flex items-center justify-between gap-4 py-2.5 text-sm">
                <Link
                  to={`/catalogue/${match.track_id}`}
                  className="min-w-0 truncate underline-offset-4 hover:underline"
                >
                  {match.filename}
                </Link>
                <span className="shrink-0 font-mono text-xs text-muted-foreground">
                  {(match.similarity * 100).toFixed(1)}% alike
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
