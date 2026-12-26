import { toast } from "sonner"

import { loadHistory, storeHistory, tidyChecks, undoable } from "@/lib/query-history"
import type { QueryHistoryEntry } from "@/lib/query-history"

/** Takes checks off the list, with a chance to undo it. Their results go once it can no longer be
 * undone. `changed` is called each time the list is different. */
function remove(gone: QueryHistoryEntry[], message: string, changed: () => void, about?: string) {
  if (!gone.length) return
  const ids = new Set(gone.map((e) => e.id))
  storeHistory(loadHistory().filter((e) => !ids.has(e.id)))
  undoable.add(gone)
  changed()
  const wipe = () => {
    if (undoable.delete(gone)) void tidyChecks().catch(() => undefined)
  }
  toast(message, {
    description: about && <span className="line-clamp-1 break-all">{about}</span>,
    action: {
      label: "Undo",
      onClick: () => {
        if (!undoable.delete(gone)) return
        // Back in its place, though others may have come or gone since.
        storeHistory([...loadHistory(), ...gone].sort((a, b) => b.timestamp - a.timestamp))
        changed()
      },
    },
    onAutoClose: wipe,
    onDismiss: wipe,
  })
}

export function clearChecks(changed: () => void) {
  remove(loadHistory(), "Recent checks cleared.", changed)
}

export function removeCheck(id: string, changed: () => void) {
  const gone = loadHistory().filter((e) => e.id === id)
  remove(gone, "Check removed.", changed, gone[0]?.filename)
}
