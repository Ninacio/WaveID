import { useCallback, useRef, useState } from "react"
import { useQueryClient } from "@tanstack/react-query"
import { Loader2, CheckCircle2, XCircle, Clock, AlertTriangle, X } from "lucide-react"
import { toast } from "sonner"

import { cn } from "@/lib/utils"
import { ingestTrack } from "@/lib/api"
import { HOUSE_FIGURE } from "@/lib/chladni"
import { count, formatBytes, trackName } from "@/lib/format"
import { Plate } from "@/components/lab/plate"
import { Button } from "@/components/ui/button"
const ACCEPTED = [".wav", ".mp3", ".au"]
// The server's limits for reference tracks (see config.py).
const MAX_MB = 150
const MAX_MINUTES = 60

type Status = "queued" | "uploading" | "done" | "error"

interface QueueItem {
  id: string
  file: File
  status: Status
  message?: string
  duplicate?: boolean
}

function validate(file: File): string | null {
  const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase()
  if (!ACCEPTED.includes(ext))
    return `WaveID can't read ${ext || "files without an extension"}. Use WAV, MP3 or AU.`
  if (file.size === 0) return "This file is empty."
  if (file.size > MAX_MB * 1024 * 1024) return `Larger than ${MAX_MB} MB.`
  return null
}

const StatusIcon = ({ status, duplicate }: { status: Status; duplicate?: boolean }) => {
  switch (status) {
    case "uploading":
      return <Loader2 className="size-5 animate-spin text-primary" />
    case "done":
      return duplicate ? (
        <AlertTriangle className="size-5 text-accent" />
      ) : (
        <CheckCircle2 className="size-5 text-signal" />
      )
    case "error":
      return <XCircle className="size-5 text-destructive" />
    default:
      return <Clock className="size-5 text-muted-foreground" />
  }
}

export function BulkIngest() {
  const queryClient = useQueryClient()
  const inputRef = useRef<HTMLInputElement>(null)
  const [items, setItems] = useState<QueueItem[]>([])
  const [dragActive, setDragActive] = useState(false)
  const [running, setRunning] = useState(false)

  const addFiles = useCallback((files: FileList | null) => {
    if (!files) return
    const next: QueueItem[] = Array.from(files).map((file) => {
      const error = validate(file)
      return {
        id: `${file.name}-${file.size}-${crypto.randomUUID()}`,
        file,
        status: error ? "error" : "queued",
        message: error ?? undefined,
      }
    })
    setItems((prev) => [...prev, ...next])
  }, [])

  const update = (id: string, patch: Partial<QueueItem>) =>
    setItems((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)))

  const runQueue = async () => {
    setRunning(true)
    let ok = 0
    let failed = 0
    // Snapshot queued items at run time.
    const queued = items.filter((it) => it.status === "queued")
    for (const item of queued) {
      update(item.id, { status: "uploading", message: undefined })
      try {
        const res = await ingestTrack(item.file)
        const dup = res.duplicate_of
        update(item.id, {
          status: "done",
          duplicate: Boolean(dup),
          message: dup
            ? `Added, but this looks like the same recording as ${trackName(dup)}.`
            : "Added",
        })
        ok += 1
        queryClient.invalidateQueries({ queryKey: ["catalogue"] })
      } catch (err) {
        update(item.id, {
          status: "error",
          message: (err as Error).message,
        })
        failed += 1
      }
    }
    setRunning(false)
    if (ok) toast.success(`Added ${count(ok, "song")}.`)
    if (failed) toast.error(`${count(failed, "file")} couldn't be added.`)
  }

  const queuedCount = items.filter((it) => it.status === "queued").length

  return (
    <section aria-label="Add songs" className="space-y-4">
      <div
        onDragOver={(e) => {
          e.preventDefault()
          if (!running) setDragActive(true)
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragActive(false)
        }}
        onDrop={(e) => {
          e.preventDefault()
          setDragActive(false)
          if (!running) addFiles(e.dataTransfer.files)
        }}
      >
        <Plate
          figure={HOUSE_FIGURE}
          grains={6000}
          agitation={running || dragActive ? 1 : 0}
          className={cn(
            "flex min-h-44 items-end rounded-xl transition-[scale] duration-300",
            dragActive && "scale-[1.01]"
          )}
        >
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={ACCEPTED.join(",")}
            className="hidden"
            onChange={(e) => {
              addFiles(e.target.files)
              e.target.value = ""
            }}
          />
          <div className="relative m-3 flex w-full flex-wrap items-center justify-between gap-3 rounded-lg bg-brass p-3 pl-5 sm:w-auto sm:gap-10">
            <div>
              <h2 className="text-xl font-semibold">
                {dragActive ? "Let go" : running ? "Adding songs" : "Add songs"}
              </h2>
              <p className="text-sm">
                Drop WAV, MP3 or AU files, up to {MAX_MB} MB and {MAX_MINUTES} minutes each
              </p>
            </div>
            <Button
              className="bg-ink text-white hover:bg-ink/85 focus-visible:outline-ink"
              onClick={() => inputRef.current?.click()}
              disabled={running}
            >
              Choose files
            </Button>
          </div>
        </Plate>
      </div>

      {items.length > 0 && (
        <div className="space-y-4 rounded-xl bg-card p-4 sm:p-5">
          <ul className="divide-y divide-border">
            {items.map((item) => (
              <li key={item.id} className="flex items-center gap-3 py-2.5">
                <span key={item.status} className="swap-in">
                  <StatusIcon status={item.status} duplicate={item.duplicate} />
                </span>
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium">{item.file.name}</div>
                  <div
                    className={cn(
                      "text-sm text-muted-foreground",
                      item.status === "error" && "text-destructive",
                      item.duplicate && "text-accent"
                    )}
                  >
                    {item.message ?? formatBytes(item.file.size)}
                  </div>
                </div>
                {!running && item.status !== "uploading" && (
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => setItems((prev) => prev.filter((it) => it.id !== item.id))}
                    className="size-9 text-muted-foreground hover:text-foreground"
                    aria-label={`Remove ${item.file.name} from the list`}
                  >
                    <X />
                  </Button>
                )}
              </li>
            ))}
          </ul>
          <div className="flex flex-wrap gap-2">
            {(running || queuedCount > 0) && (
              <Button onClick={runQueue} disabled={running}>
                {running && <Loader2 className="animate-spin" />}
                {running ? "Adding" : `Add ${count(queuedCount, "song")}`}
              </Button>
            )}
            {!running && (
              <Button variant="ghost" onClick={() => setItems([])}>
                Clear list
              </Button>
            )}
          </div>
        </div>
      )}
    </section>
  )
}
