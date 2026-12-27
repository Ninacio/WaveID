import { ChevronRight } from "lucide-react"
import { Link } from "react-router-dom"

import { count } from "@/lib/format"
import { sum } from "@/lib/set-score"
import { SHARES, useRuns, type SetScore, type Share } from "@/lib/set-tests"
import { CheckProgress } from "@/components/sets/check-progress"
import { SongStrip } from "@/components/sets/song-strip"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"

/** What a set still needs before it counts. */
function missing({ set, rows }: SetScore, running: boolean) {
  if (!rows.length) return "Needs its tracklist"
  return set.checked || running ? null : "Needs checking"
}

function words({ tally }: SetScore) {
  const { songs, found, wrong, service } = tally
  const parts = [`${found} found`, `${songs - found} missed`, `${wrong} wrong`]
  if (service) parts.push(`${service.filled} of ${count(service.gaps, "gap")} filled`)
  return parts.join(", ")
}

export function SetList({ scores }: { scores: SetScore[] }) {
  const runs = useRuns()
  return (
    <section aria-labelledby="sets">
      <h2 id="sets" className="text-xl font-semibold">
        {count(scores.length, "set")}
      </h2>
      <ol className="mt-2 divide-y divide-border">
        {scores.map((score) => {
          const { set, rows, ready } = score
          const run = runs.get(set.id)
          return (
            <li key={set.id} className="py-4">
              <Link
                to={`/sets?set=${set.id}`}
                className="group -mx-3 grid items-center gap-x-6 gap-y-2 rounded-lg px-3 py-1 transition-colors hover:bg-secondary md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]"
              >
                <span className="min-w-0">
                  <span className="block truncate text-base font-semibold">{set.name}</span>
                  <span className="block text-sm text-muted-foreground">
                    {ready ? words(score) : missing(score, run !== undefined)}
                  </span>
                </span>
                {ready ? <SongStrip rows={rows} /> : <span className="hidden md:block" />}
                <ChevronRight
                  className="hidden size-4 text-muted-foreground md:block"
                  aria-hidden="true"
                />
              </Link>
              {run && (
                <div className="mt-2">
                  <CheckProgress id={set.id} run={run} />
                </div>
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

/** The scores apart by whose music was played, as WaveID can only find what it has. */
export function ShareTable({ scores }: { scores: SetScore[] }) {
  const groups = (Object.keys(SHARES) as Share[])
    .map((share) => ({ share, some: scores.filter((s) => s.ready && s.set.share === share) }))
    .filter(({ some }) => some.length > 0)
  if (groups.length < 2) return null
  return (
    <section aria-labelledby="shares">
      <h2 id="shares" className="text-xl font-semibold">
        By whose music it was
      </h2>
      <Table className="mt-2">
        <TableHeader>
          <TableRow>
            <TableHead>Songs in the set</TableHead>
            {["Sets", "Songs", "Found", "Missed", "Wrong", "Gaps", "Filled"].map((head) => (
              <TableHead key={head} className="text-right">
                {head}
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {groups.map(({ share, some }) => {
            const { songs, found, wrong, service } = sum(some.map((s) => s.tally))
            const cells = [
              some.length,
              songs,
              found,
              songs - found,
              wrong,
              service?.gaps ?? "–",
              service?.filled ?? "–",
            ]
            return (
              <TableRow key={share}>
                <TableHead scope="row" className="font-medium text-foreground">
                  {SHARES[share]}
                </TableHead>
                {cells.map((cell, i) => (
                  <TableCell key={i} className="text-right tabular-nums">
                    {cell}
                  </TableCell>
                ))}
              </TableRow>
            )
          })}
        </TableBody>
      </Table>
    </section>
  )
}
