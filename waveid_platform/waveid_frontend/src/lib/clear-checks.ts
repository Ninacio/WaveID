import { toast } from "sonner"

import { loadHistory, storeHistory } from "@/lib/query-history"
import { tidy } from "@/lib/saved-checks"

/** Clears the list of past checks, with a chance to undo it. `changed` is called each time the
 * list is different. */
export function clearChecks(changed: () => void) {
  const before = loadHistory()
  storeHistory([])
  changed()
  // Their results go once it can no longer be undone.
  const wipe = () => void tidy(loadHistory()).catch(() => undefined)
  toast("Recent checks cleared.", {
    action: {
      label: "Undo",
      onClick: () => {
        storeHistory([...loadHistory(), ...before])
        changed()
      },
    },
    onAutoClose: wipe,
    onDismiss: wipe,
  })
}
