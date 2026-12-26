import { Link } from "react-router-dom"
import { VolumeX } from "lucide-react"

import { usePreference, volume } from "@/lib/preferences"
import { Button } from "@/components/ui/button"

/** Says why nothing can be heard, and leads to where that is changed. */
export function MutedNote({ className }: { className?: string }) {
  if (usePreference(volume) > 0) return null
  const label = "The app is muted. Change it in Settings."
  return (
    <Button variant="ghost" size="icon" className={className} asChild>
      <Link to="/settings" aria-label={label} title={label}>
        <VolumeX />
      </Link>
    </Button>
  )
}
