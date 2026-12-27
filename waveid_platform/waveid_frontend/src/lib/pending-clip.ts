import type { QueryResponse } from "@/lib/api"

/** `result` is there if the clip has already been checked. */
type Pending = { clip: File; result?: QueryResponse }

/** Hands a clip dropped or heard on one page to the Identify page. */
let pending: Pending | null = null

export function setPendingClip(clip: File, result?: QueryResponse) {
  pending = { clip, result }
}

/** Reading does not clear it, so a page that mounts twice still finds it. */
export function pendingClip(): Pending | null {
  return pending
}

export function clearPendingClip() {
  pending = null
}
