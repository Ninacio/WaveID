import { Loader2 } from "lucide-react"

import { formatDuration } from "@/lib/format"
import { checkSet, stopCheck, type Run } from "@/lib/set-tests"
import { Button } from "@/components/ui/button"

export function CheckProgress({ id, run }: { id: string; run: Run }) {
  if (run.error) {
    return (
      <p role="alert" className="flex flex-wrap items-center gap-x-3 text-sm">
        <span>Couldn&apos;t check the set: {run.error}</span>
        <Button variant="link" size="sm" className="px-0" onClick={() => checkSet(id, run.file)}>
          Try again
        </Button>
      </p>
    )
  }
  const { heard = 0, query_duration: whole = 0 } = run.progress ?? {}
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
      <span className="flex items-center gap-2">
        {run.stop && <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden="true" />}
        {!run.stop
          ? "Waiting for the set before it."
          : whole
            ? `Listened to ${formatDuration(heard)} of ${formatDuration(whole)}.`
            : "Sending the recording."}
      </span>
      {whole > 0 && (
        <progress
          value={heard}
          max={whole}
          aria-label="How far the check has got"
          className="h-1.5 min-w-24 flex-1 appearance-none overflow-hidden rounded-full bg-secondary [&::-moz-progress-bar]:bg-primary [&::-webkit-progress-bar]:bg-secondary [&::-webkit-progress-value]:bg-primary"
        />
      )}
      <Button variant="ghost" size="sm" onClick={() => stopCheck(id)}>
        Stop
      </Button>
    </div>
  )
}
