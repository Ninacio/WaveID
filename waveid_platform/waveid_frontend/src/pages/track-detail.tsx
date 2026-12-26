import { useState } from "react"
import { Link, useLocation, useNavigate, useParams } from "react-router-dom"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowLeft, Loader2, Pencil, Trash2 } from "lucide-react"
import { toast } from "sonner"

import { deleteTrack, getTrack, getTrackFileUrl, type TrackDetail } from "@/lib/api"
import { audioLevel } from "@/lib/audio"
import { figureFor, groundFor } from "@/lib/chladni"
import { formatDuration, trackName } from "@/lib/format"
import { isPlainClick, useTravel } from "@/lib/open-song"
import { EditMetadataDialog } from "@/components/catalogue/edit-metadata-dialog"
import { ConfirmDialog } from "@/components/common/confirm-dialog"
import { EmptyState } from "@/components/common/empty-state"
import { WaveformPlayer } from "@/components/common/waveform-player"
import { Plate } from "@/components/lab/plate"
import { SoundLines } from "@/components/lab/sound-lines"
import { Vinyl } from "@/components/lab/vinyl"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

// An hour-long track has thousands of segments, too many to draw at once.
const SEGMENT_PAGE = 200

function Segments({ track }: { track: TrackDetail }) {
  const [shown, setShown] = useState(SEGMENT_PAGE)
  return (
    <details className="group rounded-xl bg-card">
      <summary className="cursor-pointer rounded-xl p-5 text-lg font-semibold sm:px-7">
        How it is stored: {track.num_segments} overlapping windows
      </summary>
      <div className="px-3 pb-5 sm:px-5">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead>Window</TableHead>
              <TableHead>Starts</TableHead>
              <TableHead>Ends</TableHead>
              <TableHead>Embedding ID</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {track.segments.slice(0, shown).map((segment, index) => (
              <TableRow key={segment.segment_id}>
                <TableCell>{index + 1}</TableCell>
                <TableCell>{segment.start_time.toFixed(2)} s</TableCell>
                <TableCell>{segment.end_time.toFixed(2)} s</TableCell>
                <TableCell className="text-muted-foreground">{segment.embedding_id}</TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
        {track.segments.length > shown && (
          <div className="flex flex-wrap items-center gap-3 px-3 pt-4 text-muted-foreground">
            Showing {shown} of {track.segments.length}
            <Button variant="secondary" size="sm" onClick={() => setShown(shown + SEGMENT_PAGE)}>
              Show more
            </Button>
          </div>
        )}
      </div>
    </details>
  )
}

export function TrackDetailPage() {
  const { trackId = "" } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const [playing, setPlaying] = useState(false)
  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["track", trackId],
    queryFn: () => getTrack(trackId),
    retry: false,
  })

  const remove = useMutation({
    mutationFn: () => deleteTrack(trackId),
    onSuccess: () => {
      toast.success("Song deleted.")
      void queryClient.invalidateQueries({ queryKey: ["catalogue"] })
      navigate("/catalogue")
    },
    onError: (err: Error) => toast.error(err.message),
  })

  const travel = useTravel()
  const fromCrate = !!(useLocation().state as { crate?: boolean } | null)?.crate
  const back = (
    <Button variant="ghost" size="sm" asChild className="-ml-3 w-fit">
      <Link
        to={fromCrate ? "/dashboard" : "/catalogue"}
        onClick={(event) => {
          if (!fromCrate || !data || !isPlainClick(event)) return
          event.preventDefault()
          travel("/dashboard")
        }}
      >
        <ArrowLeft />
        {fromCrate ? "Crate" : "Catalogue"}
      </Link>
    </Button>
  )

  if (isLoading) {
    return (
      <div className="space-y-6">
        {back}
        <div className="grid grid-cols-1 gap-10 md:grid-cols-[minmax(0,26rem)_minmax(0,1fr)]">
          <Skeleton className="aspect-square" />
          <Skeleton className="h-40" />
        </div>
      </div>
    )
  }

  if (isError || !data) {
    return (
      <div className="space-y-6">
        {back}
        <EmptyState
          title="Song not found"
          description={(error as Error)?.message ?? "It may have been deleted."}
        />
      </div>
    )
  }

  const facts = [
    { name: "Artist", value: data.artist },
    { name: "Length", value: formatDuration(data.duration) },
    { name: "ISRC", value: data.isrc },
    { name: "File", value: data.filename },
  ].filter((fact) => fact.value)

  return (
    <div className="space-y-10">
      <div className="space-y-4">
        {back}
        <div className="grid grid-cols-1 items-center gap-10 md:grid-cols-[minmax(0,26rem)_minmax(0,1fr)] md:gap-16 lg:gap-24">
          <div className="relative mr-[16%] max-w-104 md:mr-0">
            <div
              className="absolute inset-y-[4%] right-0 aspect-square translate-x-[17%]"
              data-travels="vinyl"
              aria-hidden="true"
            >
              <Vinyl color={groundFor(trackId).plate} spinning={playing} />
            </div>
            <div data-travels="sleeve" className="relative">
              <Plate
                figure={figureFor(trackId)}
                ground={groundFor(trackId)}
                grains={9000}
                level={audioLevel}
                playing={playing}
                settled={fromCrate}
                className="aspect-square rounded-[4px] shadow-xl shadow-ink/25"
              />
            </div>
          </div>

          <div className="min-w-0 space-y-6">
            <h1
              className="display w-fit max-w-full text-4xl break-words sm:text-6xl"
              data-travels="name"
            >
              <SoundLines playing={playing}>{trackName(data)}</SoundLines>
            </h1>
            <dl className="flex flex-wrap gap-x-10 gap-y-3">
              {facts.map(({ name, value }) => (
                <div key={name} className="min-w-0">
                  <dt className="text-sm text-muted-foreground">{name}</dt>
                  <dd className="font-semibold break-words">{value}</dd>
                </div>
              ))}
            </dl>
            {data.tags.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {data.tags.map((tag) => (
                  <Badge key={tag} variant="secondary">
                    {tag}
                  </Badge>
                ))}
              </div>
            )}
            <div className="flex flex-wrap gap-2">
              <EditMetadataDialog
                track={data}
                trigger={
                  <Button variant="secondary">
                    <Pencil />
                    Edit details
                  </Button>
                }
              />
              <ConfirmDialog
                title="Delete this song?"
                description={`"${trackName(data)}" and its stored audio will be removed. This can't be undone.`}
                confirmLabel="Delete song"
                destructive
                onConfirm={() => remove.mutate()}
                trigger={
                  <Button variant="ghost" disabled={remove.isPending}>
                    {remove.isPending ? <Loader2 className="animate-spin" /> : <Trash2 />}
                    Delete
                  </Button>
                }
              />
            </div>
          </div>
        </div>
      </div>

      <WaveformPlayer src={getTrackFileUrl(trackId)} height={96} onPlaying={setPlaying} />
      <Segments key={trackId} track={data} />
    </div>
  )
}
