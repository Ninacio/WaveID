import { Headphones } from "lucide-react"

import { keepSound, type ListenAlong } from "@/lib/listen-along"
import { useListening } from "@/lib/use-listen-along"
import { formatTime } from "@/lib/verdict"
import { Button } from "@/components/ui/button"

/** Turns the sound of the check on and off, and says which recording is playing. */
export function ListenButton({ player }: { player: ListenAlong | null }) {
  const on = useListening(player, "on") ?? false
  const source = useListening(player, "source")
  const time = useListening(player, "time") ?? 0
  if (useListening(player, "failed")) {
    return (
      <p className="rounded-full bg-secondary px-4 py-2 text-sm text-secondary-foreground">
        Your browser can&apos;t play this file.
      </p>
    )
  }
  return (
    <Button
      variant={on ? "default" : "secondary"}
      aria-pressed={on}
      aria-label="Listen along"
      disabled={!player}
      className="tabular-nums"
      onClick={() => {
        keepSound(!on)
        if (on) player?.stop()
        else void player?.start()
      }}
    >
      <Headphones />
      {!on
        ? "Listen along"
        : source === "original"
          ? `The original, ${formatTime(time)}`
          : `Your clip, ${formatTime(time)}`}
    </Button>
  )
}
