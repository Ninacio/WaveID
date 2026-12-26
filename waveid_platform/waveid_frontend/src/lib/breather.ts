/** Milliseconds of work before the page gets a turn. */
const TURN = 6

/** Lets the page draw before going on. */
export const pageTurn = () => new Promise<void>((go) => window.setTimeout(go))

/** For long sums: call what it returns often, and it lets the page draw in between. */
export function breather() {
  let since = performance.now()
  return async () => {
    if (performance.now() - since < TURN) return
    await pageTurn()
    since = performance.now()
  }
}
