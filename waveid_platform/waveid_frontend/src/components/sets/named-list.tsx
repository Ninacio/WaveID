import { Undo2 } from "lucide-react"

import { formatDuration } from "@/lib/format"
import type { ListedSong } from "@/lib/read-songs"
import { UNSURE, WRONG, type Judged } from "@/lib/set-score"
import { linkName } from "@/lib/set-tests"
import { Button } from "@/components/ui/button"

function noteFor({ note, elsewhere, song, unsure }: Judged) {
  if (note === "elsewhere" && elsewhere) {
    return `In the tracklist, but at ${elsewhere.times.map(formatDuration).join(" and ")}. If the list's times are off, choose it here.`
  }
  if (note === "version")
    return `The tracklist has another version: ${song?.label}. Check that it counts.`
  if (note === "no-artist") return "Only the title could be compared. Check that it is this one."
  if (unsure) return "The tracklist has no name for this place, so it isn't counted."
  return null
}

/** What was named, and the song in the tracklist each name stands for. */
export function NamedList({
  id,
  side,
  title,
  judged,
  songs,
}: {
  id: string
  side: "waveid" | "service"
  title: string
  judged: Judged[]
  songs: ListedSong[]
}) {
  const choices = songs.filter((song) => !song.unnamed)
  return (
    <section aria-label={title}>
      <h2 className="text-xl font-semibold">{title}</h2>
      {judged.length === 0 ? (
        <p className="mt-2 text-muted-foreground">Nothing.</p>
      ) : (
        <ul className="mt-2 divide-y divide-border">
          {judged.map((one) => {
            const { named, song, unsure, byHand } = one
            const name = [named.artist, named.title].filter(Boolean).join(" - ")
            const note = byHand ? null : noteFor(one)
            return (
              <li
                key={named.key}
                className="grid items-center gap-x-4 gap-y-2 py-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]"
              >
                <div className="min-w-0">
                  <p className="font-medium break-words">{name}</p>
                  {named.spans.length > 0 && (
                    <p className="text-sm text-muted-foreground tabular-nums">
                      At {named.spans.map(([start]) => formatDuration(start)).join(", ")}
                    </p>
                  )}
                </div>
                <div className="flex min-w-0 items-center gap-1">
                  <select
                    aria-label={`What ${name} is in the tracklist`}
                    value={song?.key ?? (unsure ? UNSURE : WRONG)}
                    onChange={(event) => linkName(id, side, named.key, event.target.value)}
                    className="h-10 w-full min-w-0 truncate rounded-md border border-input bg-card px-3 text-sm"
                  >
                    <option value={WRONG}>Wrong name</option>
                    <option value={UNSURE}>Can&apos;t tell, leave it out</option>
                    <optgroup label="Is this song">
                      {choices.map((choice) => (
                        <option key={choice.key} value={choice.key}>
                          {choice.label}
                        </option>
                      ))}
                    </optgroup>
                  </select>
                  {byHand && (
                    <Button
                      variant="ghost"
                      size="icon"
                      aria-label={`Undo your choice for ${name}`}
                      onClick={() => linkName(id, side, named.key)}
                    >
                      <Undo2 />
                    </Button>
                  )}
                </div>
                {note && <p className="text-sm sm:col-span-2">{note}</p>}
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
