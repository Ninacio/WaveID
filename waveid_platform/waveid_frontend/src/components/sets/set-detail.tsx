import { useId, useRef } from "react"
import { ArrowLeft, Check, Minus, Trash2 } from "lucide-react"
import { Link, useNavigate } from "react-router-dom"
import { toast } from "sonner"

import { ACCEPTED, count, formatDuration } from "@/lib/format"
import type { ReadList } from "@/lib/read-songs"
import {
  changeSet,
  checkSet,
  removeSet,
  SHARES,
  useRuns,
  type SetScore,
  type Share,
} from "@/lib/set-tests"
import { ConfirmDialog } from "@/components/common/confirm-dialog"
import { isAudioFile } from "@/components/common/file-dropzone"
import { CheckProgress } from "@/components/sets/check-progress"
import { NamedList } from "@/components/sets/named-list"
import { ScoreTiles } from "@/components/sets/score-tiles"
import { SongStrip } from "@/components/sets/song-strip"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

const FIELD =
  "w-full rounded-md border border-input bg-card p-3 text-sm leading-relaxed outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/30 disabled:opacity-50"

/** What was made of the pasted text, so that a line left out doesn't go unnoticed. */
function WhatWasRead({ list, empty }: { list: ReadList; empty: string }) {
  const { songs, skipped } = list
  const nameless = songs.filter((song) => song.unnamed).length
  if (!songs.length && !skipped.length) {
    return <p className="text-sm text-muted-foreground">{empty}</p>
  }
  return (
    <div className="space-y-1 text-sm" aria-live="polite">
      <p>
        {count(songs.length - nameless, "song")} read
        {nameless > 0 && `, and ${count(nameless, "place")} without a name, which won't count`}.
      </p>
      {skipped.length > 0 && (
        <details>
          <summary className="cursor-pointer">{count(skipped.length, "line")} left out</summary>
          <ul className="mt-1 max-h-40 list-disc overflow-auto pl-5 text-muted-foreground">
            {skipped.map((line, i) => (
              <li key={i} className="break-words">
                {line.slice(0, 200)}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

function Mark({ named }: { named: boolean }) {
  return named ? (
    <Check className="ml-auto size-5" aria-label="Named" />
  ) : (
    <Minus className="ml-auto size-5 text-muted-foreground" aria-label="Missed" />
  )
}

function SongTable({ score }: { score: SetScore }) {
  const { set, rows, inCrate, service } = score
  const checked = set.checked !== null
  const timed = rows.some(({ song }) => song.times.length > 0)
  return (
    <Table>
      <TableHeader>
        <TableRow>
          {timed && <TableHead>Time</TableHead>}
          <TableHead>What was played</TableHead>
          {checked && <TableHead className="text-right">WaveID</TableHead>}
          {service && <TableHead className="text-right">Paid service</TableHead>}
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map(({ song, waveid, service: theirs }) => (
          <TableRow key={song.key}>
            {timed && (
              <TableCell className="align-top text-muted-foreground tabular-nums">
                {song.times.map(formatDuration).join(", ")}
              </TableCell>
            )}
            <TableCell className="whitespace-normal">
              <span className="font-medium break-words">{song.label}</span>
              {!waveid && (
                <span className="block text-muted-foreground">
                  {!inCrate.has(song.key)
                    ? "Not in your catalogue"
                    : checked
                      ? "Missed, though it is in your catalogue"
                      : "In your catalogue"}
                </span>
              )}
            </TableCell>
            {checked && (
              <TableCell>
                <Mark named={waveid} />
              </TableCell>
            )}
            {theirs !== null && (
              <TableCell>
                <Mark named={theirs} />
              </TableCell>
            )}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

export function SetDetail({ score, crate }: { score: SetScore; crate: number | undefined }) {
  const { set, list, reply, rows, waveid, service, ready, tally } = score
  const field = useId()
  const input = useRef<HTMLInputElement>(null)
  const navigate = useNavigate()
  const run = useRuns().get(set.id)
  const missed = rows.filter((row) => !row.waveid)
  const had = missed.filter(({ song }) => score.inCrate.has(song.key)).length
  const change = (part: Parameters<typeof changeSet>[1]) => changeSet(set.id, part)

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between gap-3">
        <Button variant="ghost" size="sm" className="-ml-3" asChild>
          <Link to="/sets">
            <ArrowLeft />
            All sets
          </Link>
        </Button>
        <ConfirmDialog
          title="Remove this set?"
          description="Its tracklist, results and score go from this browser. The recording and your catalogue stay as they are."
          confirmLabel="Remove set"
          destructive
          onConfirm={() => {
            removeSet(set.id)
            navigate("/sets", { replace: true })
          }}
          trigger={
            <Button variant="ghost" size="sm">
              <Trash2 />
              Remove set
            </Button>
          }
        />
      </div>
      <h1 className="display text-3xl break-words sm:text-4xl">
        {set.name || "Set without a name"}
      </h1>

      {run && <CheckProgress id={set.id} run={run} />}
      {!run && !set.checked && (
        <div className="flex flex-wrap items-center gap-3 rounded-xl bg-secondary p-5">
          <p className="min-w-0 flex-1 basis-60">
            WaveID hasn&apos;t listened to all of this set. Choose the recording to check it.
          </p>
          <input
            ref={input}
            type="file"
            accept={ACCEPTED.join(",")}
            className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0]
              event.target.value = ""
              if (!file) return
              if (isAudioFile(file)) checkSet(set.id, file)
              else toast.error("Use a WAV, MP3, M4A or AU file.")
            }}
          />
          <Button onClick={() => input.current?.click()}>Choose the recording</Button>
        </div>
      )}

      {ready && (
        <div className="space-y-4">
          <ScoreTiles tally={tally} />
          <SongStrip rows={rows} />
          {missed.length > 0 && (
            <p>
              {had
                ? `${had} of the ${count(missed.length, "missed song")} ${had === 1 ? "is" : "are"} in your catalogue. WaveID can't find the others without having them.`
                : "None of the missed songs are in your catalogue, so WaveID couldn't have found them."}
            </p>
          )}
          {set.checked && crate !== undefined && crate !== set.checked.crate && (
            <p className="text-sm text-muted-foreground">
              Your catalogue had {count(set.checked.crate, "song")} when this set was checked, and
              has {crate.toLocaleString("en")} now. The score is from then.
            </p>
          )}
        </div>
      )}

      <div className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.5fr)] lg:gap-12">
        <div className="space-y-8">
          <div className="space-y-2">
            <Label htmlFor={`${field}-list`} className="text-xl font-semibold">
              Real tracklist
            </Label>
            <textarea
              id={`${field}-list`}
              rows={12}
              spellCheck={false}
              value={set.tracklist}
              onChange={(event) => change({ tracklist: event.target.value })}
              placeholder={"0:00 Artist - Title\n3:35 Artist - Title\nw/ Artist - Title"}
              className={FIELD}
            />
            <WhatWasRead
              list={list}
              empty="One song on each line. With its start times, a right name at the wrong time doesn't count."
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor={`${field}-service`} className="text-xl font-semibold">
              Paid service&apos;s results
            </Label>
            <textarea
              id={`${field}-service`}
              rows={6}
              spellCheck={false}
              value={set.service}
              disabled={set.serviceEmpty}
              onChange={(event) => change({ service: event.target.value })}
              placeholder="Paste its reply, its spreadsheet, or a list of songs"
              className={FIELD}
            />
            {!set.serviceEmpty && <WhatWasRead list={reply} empty="Optional, and can wait." />}
            <label className="flex w-fit items-center gap-2 text-sm">
              <input
                type="checkbox"
                className="size-4 accent-primary"
                checked={set.serviceEmpty}
                onChange={(event) => change({ serviceEmpty: event.target.checked })}
              />
              It was asked, and named nothing
            </label>
            <p className="text-sm text-muted-foreground">
              This stays in your browser. Some services don&apos;t allow their results to be
              published, so check before you share them.
            </p>
          </div>

          <div className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor={`${field}-name`}>Name of the set</Label>
              <Input
                id={`${field}-name`}
                value={set.name}
                onChange={(event) => change({ name: event.target.value })}
              />
            </div>
            <fieldset>
              <legend className="text-sm font-medium">The songs in this set</legend>
              <div className="mt-2 space-y-2">
                {(Object.keys(SHARES) as Share[]).map((share) => (
                  <label key={share} className="flex w-fit items-center gap-2 text-sm">
                    <input
                      type="radio"
                      name={`${field}-share`}
                      className="size-4 accent-primary"
                      checked={set.share === share}
                      onChange={() => change({ share })}
                    />
                    {SHARES[share]}
                  </label>
                ))}
              </div>
            </fieldset>
          </div>
        </div>

        <div className="min-w-0 space-y-10">
          {rows.length === 0 ? (
            <p className="text-muted-foreground">
              Paste the tracklist, and each song shows up here as found or missed.
            </p>
          ) : (
            <SongTable score={score} />
          )}
          {set.checked && rows.length > 0 && (
            <NamedList
              id={set.id}
              side="waveid"
              title="What WaveID named"
              judged={waveid}
              songs={list.songs}
            />
          )}
          {service && rows.length > 0 && (
            <NamedList
              id={set.id}
              side="service"
              title="What the paid service named"
              judged={service}
              songs={list.songs}
            />
          )}
        </div>
      </div>
    </div>
  )
}
