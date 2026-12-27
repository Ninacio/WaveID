import type { SongRow } from "@/lib/set-score"
import { cn } from "@/lib/utils"

const SIDES = { waveid: "WaveID", service: "Paid service" }

/** The songs of a set in order, a cell for each: solid if it was named, faint if it wasn't. */
export function SongStrip({ rows }: { rows: SongRow[] }) {
  const sides = (["waveid", "service"] as const).filter((side) =>
    rows.some((r) => r[side] !== null)
  )
  return (
    <div
      className={cn(
        "grid items-center gap-x-3 gap-y-0.5 text-xs text-muted-foreground",
        sides.length > 1 && "grid-cols-[auto_minmax(0,1fr)]"
      )}
    >
      {sides.map((side) => {
        const named = rows.filter((row) => row[side]).length
        return (
          <div key={side} className="contents">
            {sides.length > 1 && <span aria-hidden="true">{SIDES[side]}</span>}
            <div
              role="img"
              aria-label={`${SIDES[side]} named ${named} of ${rows.length} songs`}
              className="flex gap-0.5"
            >
              {rows.map((row) => (
                <span
                  key={row.song.key}
                  title={`${row.song.label}: ${row[side] ? "named" : "missed"} by ${SIDES[side]}`}
                  className={cn(
                    "h-4 max-w-8 min-w-0 flex-1 rounded-sm",
                    row[side] ? "bg-primary" : "bg-foreground/12"
                  )}
                />
              ))}
            </div>
          </div>
        )
      })}
    </div>
  )
}
