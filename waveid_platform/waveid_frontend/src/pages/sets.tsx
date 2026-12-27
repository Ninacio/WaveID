import { useQuery } from "@tanstack/react-query"
import { Download } from "lucide-react"
import { useSearchParams } from "react-router-dom"

import { getCatalogue } from "@/lib/api"
import { sum, type Tally } from "@/lib/set-score"
import { SHARES, useScores, useStorageFull, type SetScore } from "@/lib/set-tests"
import { saveText, sheet } from "@/lib/tracklist"
import { PageHeader } from "@/components/common/page-header"
import { AddSet } from "@/components/sets/add-set"
import { ScoreTiles } from "@/components/sets/score-tiles"
import { SetDetail } from "@/components/sets/set-detail"
import { SetList, ShareTable } from "@/components/sets/set-list"
import { Button } from "@/components/ui/button"

const HEAD = [
  "Set",
  "Songs in the set",
  "Songs played",
  "Found by WaveID",
  "Missed by WaveID",
  "Wrong names, WaveID",
  "Found by the service",
  "Wrong names, service",
  "Gaps left by the service",
  "Gaps WaveID filled",
]

function cells({ songs, found, wrong, service }: Tally) {
  const theirs = service
    ? [service.found, service.wrong, service.gaps, service.filled]
    : ["", "", "", ""]
  return [songs, found, songs - found, wrong, ...theirs].map(String)
}

function saveScores(ready: SetScore[], total: Tally) {
  const rows = ready.map(({ set, tally }) => [set.name, SHARES[set.share], ...cells(tally)])
  saveText("set scores.csv", sheet([HEAD, ...rows, ["All sets", "", ...cells(total)]]), "text/csv")
}

export function SetsPage() {
  const scores = useScores()
  const full = useStorageFull()
  const { data: catalogue } = useQuery({ queryKey: ["catalogue"], queryFn: getCatalogue })
  const id = useSearchParams()[0].get("set")
  const open = scores.find(({ set }) => set.id === id)

  const ready = scores.filter((score) => score.ready)
  const total = sum(ready.map(({ tally }) => tally))

  const warning = full && (
    <p role="alert" className="mb-6 rounded-xl bg-secondary p-5">
      This browser has no room to keep your last change, so it will be gone when you close the page.
      Remove a set, or clear some recent checks.
    </p>
  )
  if (open) {
    return (
      <>
        {warning}
        {/* A new one for each set, so that nothing typed in one shows up in another. */}
        <SetDetail key={open.set.id} score={open} crate={catalogue?.length} />
      </>
    )
  }

  return (
    <>
      {warning}
      <div className="space-y-10">
        {id && (
          <p role="status" className="rounded-xl bg-secondary p-5">
            That set isn&apos;t in this browser.
          </p>
        )}
        <PageHeader
          title="Set checker"
          description="Score WaveID on DJ sets whose real tracklist you know: what it found, what it missed and what it got wrong. Add your songs to the catalogue first, or the score isn't fair."
          actions={
            ready.length > 0 && (
              <Button variant="outline" onClick={() => saveScores(ready, total)}>
                <Download />
                Save scores
              </Button>
            )
          }
        />
        {ready.length > 0 && (
          <div className="space-y-3">
            <ScoreTiles tally={total} />
            {ready.length < scores.length && (
              <p className="text-sm text-muted-foreground">
                From {ready.length} of {scores.length} sets. The others still need a check or a
                tracklist.
              </p>
            )}
          </div>
        )}
        {scores.length > 0 && <SetList scores={scores} />}
        <ShareTable scores={scores} />
        <AddSet known={scores.map(({ set }) => set.name)} />
      </div>
    </>
  )
}
