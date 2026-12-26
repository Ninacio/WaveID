import { Link } from "react-router-dom"
import { ChevronRight } from "lucide-react"

import type { QueryHistoryEntry } from "@/lib/query-history"
import { count } from "@/lib/format"
import { useSongNames, type NameSong } from "@/lib/songs"
import { ConfidenceBadge } from "@/components/common/confidence-badge"
import { Print } from "@/components/lab/print"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"

function timeAgo(timestamp: number): string {
  const minutes = Math.floor((Date.now() - timestamp) / 60000)
  if (minutes < 1) return "Just now"
  if (minutes < 60) return `${minutes} min ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours} h ago`
  return new Date(timestamp).toLocaleDateString()
}

const LEVELS = [
  { level: "high", variant: "success" },
  { level: "medium", variant: "warning" },
  { level: "low", variant: "secondary" },
] as const

/** The songs a check found, or its verdict if it found none. */
function summary(entry: QueryHistoryEntry, nameSong: NameSong) {
  const songs = entry.songs ?? []
  const called = (id: string | undefined, filename: string) => nameSong(id, filename).name
  const whole =
    entry.topMatch && entry.confidenceLabel !== "low"
      ? called(entry.trackId, entry.topMatch.filename)
      : null
  if (songs.length > 1) {
    return {
      print: songs[0].trackId,
      title: `${count(songs.length, "song")} found`,
      names: songs.map((s) => called(s.trackId, s.filename)).join(", "),
      badges: LEVELS.map(({ level, variant }) => {
        const some = songs.filter((s) => s.confidence === level).length
        return (
          some > 0 && (
            <Badge key={level} variant={variant}>
              {some} {level}
              <span className="sr-only"> confidence</span>
            </Badge>
          )
        )
      }),
    }
  }
  // One song clearly heard within a clip that doesn't match as a whole.
  if (songs.length === 1 && entry.confidenceLabel === "low" && songs[0].confidence !== "low") {
    return {
      print: songs[0].trackId,
      title: called(songs[0].trackId, songs[0].filename),
      badges: <ConfidenceBadge label={songs[0].confidence} />,
    }
  }
  return {
    print: entry.trackId ?? entry.filename,
    title: whole ?? "No clear match",
    badges: <ConfidenceBadge label={entry.confidenceLabel} />,
  }
}

function Row({ entry }: { entry: QueryHistoryEntry }) {
  const { print, title, names, badges } = summary(entry, useSongNames())
  const inside = (
    <>
      <Print id={print} className="w-11" />
      <span className="min-w-0 flex-1">
        <span className="block truncate font-semibold">{title}</span>
        {names && <span className="block truncate text-sm">{names}</span>}
        <span className="block truncate text-sm text-muted-foreground">
          {timeAgo(entry.timestamp)}
          {entry.songs && !entry.scanned && ", stopped early"}, from {entry.filename}
        </span>
      </span>
    </>
  )
  // Only the verdict on the whole clip is known, which can mislead for one with several songs.
  if (!entry.clip) {
    return (
      <div className="flex items-center gap-3 py-3">
        {inside}
        <span className="shrink-0 text-sm text-muted-foreground">Not saved</span>
      </div>
    )
  }
  return (
    <Link
      to={`/query?check=${entry.id}`}
      className="-mx-3 flex items-center gap-3 rounded-lg px-3 py-3 transition-colors hover:bg-secondary"
    >
      {inside}
      <span className="flex shrink-0 flex-col items-end gap-1">{badges}</span>
      <ChevronRight className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />
    </Link>
  )
}

export function RecentChecks({
  history,
  limit,
  onClear,
}: {
  history: QueryHistoryEntry[]
  limit?: number
  onClear?: () => void
}) {
  const shown = history.slice(0, limit)
  return (
    <section aria-label="Recent checks">
      <div className="flex min-h-8 items-center justify-between gap-3">
        <h2 className="text-xl font-semibold">Recent checks</h2>
        {onClear && history.length > 0 && (
          <Button variant="ghost" size="sm" onClick={onClear}>
            Clear
          </Button>
        )}
      </div>
      {history.length === 0 ? (
        <p className="mt-2 text-muted-foreground">
          Clips you check are kept here with their results, in this browser only.
        </p>
      ) : (
        <>
          <ul className="mt-2 divide-y divide-border">
            {shown.map((entry) => (
              <li key={entry.id}>
                <Row entry={entry} />
              </li>
            ))}
          </ul>
          {shown.some((entry) => !entry.clip) && (
            <p className="mt-3 text-sm text-muted-foreground">
              Checks marked &ldquo;Not saved&rdquo; are from before results were kept. Check the
              clip again to see its songs.
            </p>
          )}
        </>
      )}
    </section>
  )
}
