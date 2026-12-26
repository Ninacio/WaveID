import { flushSync } from "react-dom"

/** Changes the theme, which spreads out from an element like a ripple. */
export async function spreadTheme(from: Element, change: () => void) {
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches
  if (!document.startViewTransition || calm) return change()
  const box = from.getBoundingClientRect()
  const x = box.left + box.width / 2
  const y = box.top + box.height / 2
  const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
  const transition = document.startViewTransition(() => flushSync(change))
  try {
    await transition.ready
  } catch {
    // The browser skipped the animation; the theme has changed all the same.
    return
  }
  document.documentElement.animate(
    { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
    {
      duration: 620,
      easing: "cubic-bezier(0.65, 0, 0.35, 1)",
      pseudoElement: "::view-transition-new(root)",
    }
  )
}
