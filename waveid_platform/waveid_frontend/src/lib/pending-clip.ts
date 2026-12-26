/** Hands a clip dropped on one page to the Identify page. */
let clip: File | null = null

export function setPendingClip(file: File) {
  clip = file
}

/** Reading does not clear it, so a page that mounts twice still finds it. */
export function pendingClip(): File | null {
  return clip
}

export function clearPendingClip() {
  clip = null
}
