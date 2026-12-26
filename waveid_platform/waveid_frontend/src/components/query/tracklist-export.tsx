import { useMemo, useState } from "react"
import { Copy, Download, ListMusic } from "lucide-react"
import { toast } from "sonner"

import type { MixResponse } from "@/lib/api"
import { useSongNames } from "@/lib/songs"
import { FORMATS, saveTracklist, type Format } from "@/lib/tracklist"
import { Segmented } from "@/components/lab/segmented"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"

const OPTIONS = (Object.keys(FORMATS) as Format[]).map((value) => ({
  value,
  label: FORMATS[value].label,
}))

/** The songs of a set as a tracklist, to copy or to keep as a file. */
export function TracklistExport({ filename, mix }: { filename: string; mix: MixResponse }) {
  const nameSong = useSongNames()
  const [open, setOpen] = useState(false)
  const [format, setFormat] = useState<Format>("text")
  const contents = useMemo(
    () => (open ? FORMATS[format].write(filename, mix, nameSong) : ""),
    [open, format, filename, mix, nameSong]
  )

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(contents)
      toast.success("Tracklist copied.")
    } catch {
      toast.error("Your browser blocked copying.")
    }
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button variant="outline">
          <ListMusic />
          Export tracklist
        </Button>
      </DialogTrigger>
      <DialogContent className="grid-cols-1 sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>Export tracklist</DialogTitle>
          <DialogDescription>{FORMATS[format].about}</DialogDescription>
        </DialogHeader>
        <Segmented
          label="Kind of tracklist"
          value={format}
          onChange={setFormat}
          options={OPTIONS}
          className="w-fit max-w-full"
        />
        <pre
          tabIndex={0}
          aria-label="Preview"
          className="max-h-72 overflow-auto rounded-md bg-muted p-4 font-sans text-sm leading-relaxed tabular-nums"
        >
          {contents.trimEnd()}
        </pre>
        <DialogFooter>
          <Button variant="outline" onClick={() => void copy()}>
            <Copy />
            Copy
          </Button>
          <Button onClick={() => saveTracklist(format, filename, contents)}>
            <Download />
            Download
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
