import { Loader2 } from "lucide-react"
import { Link } from "react-router-dom"

import { useMixScan } from "@/lib/mix-scan"
import { formatTime } from "@/lib/verdict"
import { ConfidenceBadge } from "@/components/common/confidence-badge"
import { Button } from "@/components/ui/button"

export function MixSongs({ scan }: { scan: ReturnType<typeof useMixScan> }) {
  const sections = scan.data?.sections ?? []

  return (
    <section className="mb-9 border-y border-border py-5" aria-live="polite">
      <h2 className="text-sm font-medium">Songs in this clip</h2>
      {scan.isPending ? (
        <p className="mt-2 flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
          Listening through the clip. A long mix can take a minute or two.
        </p>
      ) : scan.isError ? (
        <p className="mt-2 flex flex-wrap items-center gap-x-3 text-sm text-muted-foreground">
          Couldn&apos;t scan the clip: {scan.error.message}
          <Button variant="link" size="sm" onClick={() => scan.refetch()}>
            Try again
          </Button>
        </p>
      ) : sections.length === 0 ? (
        <p className="mt-2 text-sm text-muted-foreground">
          No part of the clip fits a track in your catalogue.
        </p>
      ) : (
        <ol className="mt-2 divide-y divide-border">
          {sections.map((s) => (
            <li
              key={`${s.track_id}-${s.query_start}`}
              className="grid grid-cols-[5.5rem_minmax(0,1fr)] items-center gap-x-4 gap-y-1 py-2.5 text-sm sm:grid-cols-[6.5rem_minmax(0,1fr)_auto]"
            >
              <span className="font-mono text-xs tabular-nums">
                {formatTime(s.query_start)}–{formatTime(s.query_end)}
              </span>
              <span className="min-w-0">
                <Link
                  to={`/catalogue/${s.track_id}`}
                  className="block truncate font-medium underline-offset-4 hover:underline"
                >
                  {s.filename}
                </Link>
                <span className="block text-xs text-muted-foreground">
                  From {formatTime(s.ref_start)} in the track
                </span>
              </span>
              <span className="col-start-2 justify-self-start sm:col-start-3">
                <ConfidenceBadge label={s.confidence_label} />
              </span>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
