import { useEffect } from "react"

/** Puts the avatar in the browser tab in place of the logo while a clip is being listened to:
 * a long set takes a while, and people look at something else meanwhile. */
export function useTabIcon(listening: boolean) {
  useEffect(() => {
    const icon = document.querySelector<HTMLLinkElement>('link[rel="icon"]')
    if (!icon || !listening) return
    const logo = icon.getAttribute("href") ?? "/favicon.svg"
    icon.href = "/listening.svg"
    return () => {
      icon.href = logo
    }
  }, [listening])
}
