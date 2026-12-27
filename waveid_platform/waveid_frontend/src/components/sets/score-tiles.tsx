import type { ReactNode } from "react"

import type { Tally } from "@/lib/set-score"

const percent = (part: number, whole: number) => `${Math.round((100 * part) / whole)}%`

function Tile({
  label,
  value,
  children,
}: {
  label: string
  value: ReactNode
  children: ReactNode
}) {
  return (
    <div className="bg-card p-4 sm:p-5">
      <dt className="text-sm font-medium">{label}</dt>
      <dd className="mt-1">
        <span className="block text-4xl font-semibold tracking-tight [font-variant-numeric:normal]">
          {value}
        </span>
        <span className="mt-1 block text-sm text-muted-foreground">{children}</span>
      </dd>
    </div>
  )
}

const of = (whole: number) => (
  <span className="ml-1 text-xl font-medium text-muted-foreground"> of {whole}</span>
)

export function ScoreTiles({ tally }: { tally: Tally }) {
  const { songs, found, wrong, service } = tally
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-xl bg-border lg:grid-cols-4">
      <Tile
        label="Songs found"
        value={
          <>
            {found}
            {of(songs)}
          </>
        }
      >
        {percent(found, songs)} of what was played
      </Tile>
      <Tile label="Songs missed" value={songs - found}>
        {percent(songs - found, songs)} of what was played
      </Tile>
      <Tile label="Wrong names" value={wrong}>
        Named, but not what was playing
      </Tile>
      {service ? (
        <Tile
          label="Gaps filled"
          value={
            <>
              {service.filled}
              {of(service.gaps)}
            </>
          }
        >
          {service.gaps
            ? `${percent(service.filled, service.gaps)} of the songs the paid service missed`
            : "The paid service missed nothing"}
        </Tile>
      ) : (
        <Tile label="Gaps filled" value={<span aria-label="Not known yet">–</span>}>
          Needs the paid service&apos;s results
        </Tile>
      )}
    </dl>
  )
}
