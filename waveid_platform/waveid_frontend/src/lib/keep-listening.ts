/** Checking what the microphone hears while it still listens, so that it can stop once it is
 * sure. The times are in seconds. */

/** One song ends by itself. A set goes on until it is stopped. */
export type ListenFor = "song" | "set"

/** How long to go on for one song without a sure answer. */
export const SONG_SECONDS = 60
/** The first check, and how far apart the others are at least. */
export const FIRST_CHECK = 7
export const CHECK_EVERY = 5
/** Each check only takes the latest part. A remix or a noisy room can hide a song in one part
 * and not in the next, and a short part is quick to check. */
export const CHECK_SECONDS = 15

/** Whether it is time for a check, `last` being when the one before began, or 0. */
export function checkDue(seconds: number, last: number): boolean {
  return seconds >= (last ? last + CHECK_EVERY : FIRST_CHECK)
}

const STORE = "waveid.listenFor"

export function wantedListen(): ListenFor {
  try {
    return localStorage.getItem(STORE) === "set" ? "set" : "song"
  } catch {
    return "song"
  }
}

export function keepListen(choice: ListenFor) {
  try {
    localStorage.setItem(STORE, choice)
  } catch {
    // Private windows may refuse; it still holds until the page is left.
  }
}
