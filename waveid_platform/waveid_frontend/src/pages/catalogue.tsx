import { useMemo, useState } from "react"
import { Link } from "react-router-dom"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { LayoutGrid, List, Loader2, Pause, Pencil, Play, Search, Trash2 } from "lucide-react"
import { toast } from "sonner"

import { deleteTrack, getCatalogue, resetCatalogue, type CatalogueTrack } from "@/lib/api"
import { groundFor } from "@/lib/chladni"
import { count, formatDuration, trackName } from "@/lib/format"
import { togglePreview, usePreview } from "@/lib/preview"
import { cn } from "@/lib/utils"
import { BulkIngest } from "@/components/catalogue/bulk-ingest"
import { EditMetadataDialog } from "@/components/catalogue/edit-metadata-dialog"
import { ConfirmDialog } from "@/components/common/confirm-dialog"
import { PageHeader } from "@/components/common/page-header"
import { Print } from "@/components/lab/print"
import { Segmented } from "@/components/lab/segmented"
import { Vinyl } from "@/components/lab/vinyl"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

/** The server only clears the whole catalogue for the computer it runs on. */
const AT_HOME = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname)

type View = "sleeves" | "list"
const VIEW_KEY = "waveid.catalogueView"
/** A label's catalogue has thousands of songs, too many to draw at once. */
const PAGE = 60

function Actions({ track, onDelete }: { track: CatalogueTrack; onDelete: () => void }) {
  return (
    <div className="flex shrink-0">
      <EditMetadataDialog
        track={track}
        trigger={
          <Button
            variant="ghost"
            size="icon"
            className="size-9 text-muted-foreground hover:text-foreground"
            aria-label={`Edit ${trackName(track)}`}
          >
            <Pencil />
          </Button>
        }
      />
      <ConfirmDialog
        title="Delete this song?"
        description={`"${trackName(track)}" and its stored audio will be removed. This can't be undone.`}
        confirmLabel="Delete song"
        destructive
        onConfirm={onDelete}
        trigger={
          <Button
            variant="ghost"
            size="icon"
            className="size-9 text-muted-foreground hover:text-destructive"
            aria-label={`Delete ${trackName(track)}`}
          >
            <Trash2 />
          </Button>
        }
      />
    </div>
  )
}

function PlayButton({ track, className }: { track: CatalogueTrack; className?: string }) {
  const preview = usePreview()
  const playing = preview.playing && preview.trackId === track.track_id
  const ground = groundFor(track.track_id)
  return (
    <button
      type="button"
      onClick={() => void togglePreview(track.track_id)}
      aria-label={`${playing ? "Pause" : "Play"} ${trackName(track)}`}
      className={cn(
        "grid place-items-center rounded-full transition-[scale,opacity] hover:scale-105 active:scale-95",
        className
      )}
      style={{ backgroundColor: ground.sand, color: ground.plate }}
    >
      {playing ? (
        <Pause className="size-[45%] fill-current" />
      ) : (
        <Play className="size-[45%] translate-x-px fill-current" />
      )}
    </button>
  )
}

function Sleeve({ track, onDelete }: { track: CatalogueTrack; onDelete: () => void }) {
  const preview = usePreview()
  const { track_id: id } = track
  const active = preview.trackId === id && preview.playing
  return (
    <li className="group">
      <div className="relative pr-[18%]">
        <div
          className={cn(
            "absolute inset-y-[4%] right-[20%] aspect-square transition-transform duration-500 ease-(--ease-settle)",
            active
              ? "translate-x-[19%]"
              : "group-focus-within:translate-x-[19%] group-hover:translate-x-[19%]"
          )}
          aria-hidden="true"
        >
          <Vinyl color={groundFor(id).plate} spinning={active} />
        </div>
        <Link
          to={`/catalogue/${id}`}
          className="relative block rounded-[3px]"
          aria-label={`Open ${trackName(track)}`}
        >
          <Print id={id} resolution={240} className="w-full shadow-md shadow-ink/20" />
        </Link>
        <PlayButton
          track={track}
          className={cn(
            "absolute bottom-3 left-3 size-12 focus-visible:opacity-100",
            active ? "opacity-100" : "group-hover:opacity-100 pointer-fine:opacity-0"
          )}
        />
      </div>
      <div className="mt-3 flex items-start justify-between gap-1 pr-[10%]">
        <div className="min-w-0 pt-1">
          <p className="truncate font-semibold">{trackName(track)}</p>
          <p className="truncate text-sm text-muted-foreground">
            {[track.artist, formatDuration(track.duration)].filter(Boolean).join(", ")}
          </p>
        </div>
        {/* No room for these on a phone; the song's own page has them. */}
        <div className="hidden sm:block">
          <Actions track={track} onDelete={onDelete} />
        </div>
      </div>
    </li>
  )
}

export function CataloguePage() {
  const queryClient = useQueryClient()
  const [filter, setFilter] = useState("")
  const [shown, setShown] = useState(PAGE)
  const [view, setView] = useState<View>(() =>
    localStorage.getItem(VIEW_KEY) === "list" ? "list" : "sleeves"
  )

  const { data, isLoading, isError, error } = useQuery({
    queryKey: ["catalogue"],
    queryFn: getCatalogue,
  })

  const filtered = useMemo(() => {
    const newest = [...(data ?? [])].reverse()
    const text = filter.trim().toLowerCase()
    if (!text) return newest
    return newest.filter((track) =>
      [track.filename, track.title, track.artist, ...track.tags].some((field) =>
        field?.toLowerCase().includes(text)
      )
    )
  }, [data, filter])
  const total = data?.length ?? 0
  const visible = filtered.slice(0, shown)

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["catalogue"] })
  const remove = useMutation({
    mutationFn: (trackId: string) => deleteTrack(trackId),
    onSuccess: () => {
      toast.success("Song deleted.")
      void refresh()
    },
    onError: (err: Error) => toast.error(err.message),
  })
  const reset = useMutation({
    mutationFn: resetCatalogue,
    onSuccess: () => {
      toast.success("Catalogue cleared.")
      void refresh()
    },
    onError: (err: Error) => toast.error(err.message),
  })

  return (
    <div className="space-y-8">
      <PageHeader
        title="Catalogue"
        description="The songs every clip is compared with. Each has its own figure, so you can spot it at a glance."
      />

      <BulkIngest />

      {isLoading ? (
        <div className="grid grid-cols-2 gap-6 md:grid-cols-3 lg:grid-cols-4">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} className="aspect-square" />
          ))}
        </div>
      ) : isError ? (
        <p className="text-destructive">Couldn&apos;t load the catalogue: {error.message}</p>
      ) : total > 0 ? (
        <section aria-label="Songs" className="space-y-6">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="mr-auto text-xl font-semibold">
              {filter.trim()
                ? `${filtered.length} of ${count(total, "song")}`
                : count(total, "song")}
            </h2>
            <div className="relative w-full sm:w-72">
              <Search className="absolute top-1/2 left-3.5 size-4 -translate-y-1/2 text-muted-foreground" />
              <Input
                type="search"
                value={filter}
                onChange={(event) => {
                  setFilter(event.target.value)
                  setShown(PAGE)
                }}
                placeholder="Search name, artist or tag"
                aria-label="Search songs"
                className="rounded-full pl-10"
              />
            </div>
            <Segmented
              label="Show as"
              value={view}
              onChange={(next) => {
                setView(next)
                localStorage.setItem(VIEW_KEY, next)
              }}
              options={[
                {
                  value: "sleeves",
                  label: (
                    <>
                      <LayoutGrid /> Sleeves
                    </>
                  ),
                },
                {
                  value: "list",
                  label: (
                    <>
                      <List /> List
                    </>
                  ),
                },
              ]}
            />
          </div>

          {filtered.length === 0 ? (
            <p className="py-10 text-center text-muted-foreground">
              No song matches &ldquo;{filter.trim()}&rdquo;.
            </p>
          ) : view === "sleeves" ? (
            <ul className="grid grid-cols-2 gap-x-3 gap-y-7 sm:gap-x-6 sm:gap-y-9 md:grid-cols-3 lg:grid-cols-4">
              {visible.map((track) => (
                <Sleeve
                  key={track.track_id}
                  track={track}
                  onDelete={() => remove.mutate(track.track_id)}
                />
              ))}
            </ul>
          ) : (
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Song</TableHead>
                  <TableHead className="hidden sm:table-cell">Artist</TableHead>
                  <TableHead className="text-right">Length</TableHead>
                  <TableHead className="w-0">
                    <span className="sr-only">Actions</span>
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {visible.map((track) => (
                  <TableRow key={track.track_id}>
                    <TableCell className="max-w-0 w-full">
                      <div className="flex items-center gap-3">
                        <Print id={track.track_id} className="w-11" />
                        <PlayButton track={track} className="size-9 shrink-0" />
                        <div className="min-w-0">
                          <Link
                            to={`/catalogue/${track.track_id}`}
                            className="block truncate text-base font-semibold underline-offset-4 hover:underline"
                          >
                            {trackName(track)}
                          </Link>
                          {track.title && (
                            <span className="block truncate text-muted-foreground">
                              {track.filename}
                            </span>
                          )}
                        </div>
                      </div>
                    </TableCell>
                    <TableCell className="hidden max-w-48 truncate sm:table-cell">
                      {track.artist}
                    </TableCell>
                    <TableCell className="text-right">{formatDuration(track.duration)}</TableCell>
                    <TableCell>
                      <Actions track={track} onDelete={() => remove.mutate(track.track_id)} />
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}

          {filtered.length > shown && (
            <div className="flex justify-center">
              <Button variant="secondary" onClick={() => setShown(shown + PAGE)}>
                Show more songs
              </Button>
            </div>
          )}

          {AT_HOME && (
            <div className="flex justify-end border-t border-border pt-5">
              <ConfirmDialog
                title="Clear the entire catalogue?"
                description={`This permanently deletes ${count(total, "song")}, their stored audio and any clips that earlier versions saved. It can't be undone.`}
                typed="delete all"
                confirmLabel="Delete every song"
                destructive
                onConfirm={() => reset.mutate()}
                trigger={
                  <Button
                    variant="ghost"
                    size="sm"
                    disabled={reset.isPending}
                    className="text-muted-foreground hover:text-destructive"
                  >
                    {reset.isPending ? <Loader2 className="animate-spin" /> : <Trash2 />}
                    Clear the catalogue
                  </Button>
                }
              />
            </div>
          )}
        </section>
      ) : null}
    </div>
  )
}
