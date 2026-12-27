import { useRef, useState } from "react"
import { Plus } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { toast } from "sonner"

import { ACCEPTED, count } from "@/lib/format"
import { loadHistory } from "@/lib/query-history"
import { MIX_SECONDS } from "@/lib/scan-length"
import { readCheck } from "@/lib/saved-checks"
import { addChecked, addFile } from "@/lib/set-tests"
import { isAudioFile } from "@/components/common/file-dropzone"
import { Button } from "@/components/ui/button"

/** A new recording, or one that was already checked. */
export function AddSet({ known }: { known: string[] }) {
  const navigate = useNavigate()
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  // Only whole checks of something long enough to be a set.
  const [recent] = useState(() =>
    loadHistory().filter((e) => e.scanned && e.clip && (e.heard ?? 0) >= MIX_SECONDS)
  )
  const left = recent.filter((e) => !known.includes(e.filename.replace(/\.[^.]+$/, ""))).slice(0, 5)
  const open = (id: string) => navigate(`/sets?set=${id}`)

  const add = (picked: FileList) => {
    const files = [...picked].filter(isAudioFile)
    if (files.length < picked.length) toast.error("Use WAV, MP3, M4A or AU files.")
    const ids = files.map(addFile)
    if (ids.length === 1) open(ids[0])
  }

  const reuse = async (id: string, filename: string) => {
    try {
      const mix = (await readCheck(id))?.mix
      if (!mix?.done) throw new Error("The results of that check aren't in this browser any more.")
      open(await addChecked(filename, mix))
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "That check couldn't be opened.")
    }
  }

  return (
    <section aria-labelledby="add-set" className="grid gap-x-10 gap-y-6 lg:grid-cols-2">
      <div
        onDragOver={(event) => {
          event.preventDefault()
          setOver(true)
        }}
        onDragLeave={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setOver(false)
        }}
        onDrop={(event) => {
          event.preventDefault()
          setOver(false)
          add(event.dataTransfer.files)
        }}
        className={`rounded-xl bg-brass p-6 text-ink transition-[scale] duration-200 sm:p-8 ${over ? "scale-[1.01]" : ""}`}
      >
        <h2 id="add-set" className="text-xl font-semibold">
          {over ? "Let go" : "Add a set"}
        </h2>
        <p className="mt-1 max-w-[48ch]">
          Drop one recording or all ten. They are checked one after another, and you can paste each
          tracklist while that goes on.
        </p>
        <input
          ref={input}
          type="file"
          multiple
          accept={ACCEPTED.join(",")}
          className="hidden"
          onChange={(event) => {
            if (event.target.files) add(event.target.files)
            event.target.value = ""
          }}
        />
        <Button
          className="mt-4 bg-ink text-white hover:bg-ink/85 focus-visible:outline-ink"
          onClick={() => input.current?.click()}
        >
          Choose recordings
        </Button>
      </div>
      {left.length > 0 && (
        <div>
          <h3 className="font-semibold">Already checked on this computer</h3>
          <ul className="mt-1 divide-y divide-border">
            {left.map((entry) => (
              <li key={entry.id} className="flex items-center gap-3 py-2">
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-medium">{entry.filename}</span>
                  <span className="block text-sm text-muted-foreground">
                    {count(entry.songs?.length ?? 0, "song")} found,{" "}
                    {new Date(entry.timestamp).toLocaleDateString()}
                  </span>
                </span>
                <Button
                  variant="outline"
                  size="sm"
                  aria-label={`Score ${entry.filename}`}
                  onClick={() => void reuse(entry.id, entry.filename)}
                >
                  <Plus />
                  Score it
                </Button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}
