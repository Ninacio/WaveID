import { ListChecks } from "lucide-react"
import { useNavigate } from "react-router-dom"
import { toast } from "sonner"

import type { MixResponse } from "@/lib/api"
import { addChecked } from "@/lib/set-tests"
import { Button } from "@/components/ui/button"

/** Takes a finished check to the set checker, to hold it against the real tracklist. */
export function ScoreButton({ filename, mix }: { filename: string; mix: MixResponse }) {
  const navigate = useNavigate()
  return (
    <Button
      variant="outline"
      onClick={() =>
        addChecked(filename, mix).then(
          (id) => navigate(`/sets?set=${id}`),
          (error: Error) => toast.error(error.message)
        )
      }
    >
      <ListChecks />
      Score this set
    </Button>
  )
}
