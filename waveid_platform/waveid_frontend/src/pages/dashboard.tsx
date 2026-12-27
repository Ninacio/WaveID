import { useMemo, useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import { useQuery } from "@tanstack/react-query"

import { getCatalogue, type QueryResponse } from "@/lib/api"
import { count, formatDuration } from "@/lib/format"
import { setPendingClip } from "@/lib/pending-clip"
import { loadHistory } from "@/lib/query-history"
import { EmptyState } from "@/components/common/empty-state"
import { FileDropzone } from "@/components/common/file-dropzone"
import { PageHeader } from "@/components/common/page-header"
import { Crate } from "@/components/lab/crate"
import { RecentChecks } from "@/components/query/recent-checks"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"

export function DashboardPage() {
  const navigate = useNavigate()
  const [history, setHistory] = useState(loadHistory)
  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ["catalogue"],
    queryFn: getCatalogue,
  })
  // The newest in front.
  const tracks = useMemo(() => data?.toReversed() ?? [], [data])
  const check = (clip: File, result?: QueryResponse) => {
    setPendingClip(clip, result)
    navigate("/query")
  }
  const seconds = tracks.reduce((sum, track) => sum + track.duration, 0)

  return (
    <div className="space-y-6">
      <PageHeader
        title={tracks.length ? `${count(tracks.length, "song")} in your crate` : "Your crate"}
        description={
          tracks.length > 0 &&
          `${formatDuration(seconds)} of music to check clips against. Flip through them, and open one to see more.`
        }
        actions={
          <Button variant="secondary" asChild>
            <Link to="/catalogue">Add songs</Link>
          </Button>
        }
      />

      {isLoading ? (
        <Skeleton className="h-156 w-full" />
      ) : isError ? (
        <EmptyState
          title="The server isn't answering"
          description="Start the WaveID backend, then try again."
          action={
            <Button className="bg-ink text-white hover:bg-ink/85" onClick={() => void refetch()}>
              Try again
            </Button>
          }
        />
      ) : tracks.length === 0 ? (
        <EmptyState
          title="No songs yet"
          mood="listening"
          description="Add the songs you want to recognise, then check clips against them."
          action={
            <Button className="bg-ink text-white hover:bg-ink/85" asChild>
              <Link to="/catalogue">Add songs</Link>
            </Button>
          }
        />
      ) : (
        <Crate tracks={tracks} />
      )}

      <div className="grid grid-cols-1 gap-8 lg:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)] lg:gap-12">
        <section aria-label="Identify a clip">
          <FileDropzone
            file={null}
            title="What's playing?"
            hint="Drop a clip or a whole set: WAV, MP3, M4A or AU"
            onFile={(file) => file && check(file)}
            onHeard={check}
          />
        </section>
        <RecentChecks history={history} limit={4} onChange={() => setHistory(loadHistory())} />
      </div>
    </div>
  )
}
