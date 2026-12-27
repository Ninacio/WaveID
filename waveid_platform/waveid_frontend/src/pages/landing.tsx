import { useEffect, useState } from "react"
import { useNavigate } from "react-router-dom"
import { toast } from "sonner"

import { BRASS, type Ground } from "@/lib/chladni"
import { setPendingClip } from "@/lib/pending-clip"
import { isAudioFile } from "@/components/common/file-dropzone"
import { Bench, type Take } from "@/components/landing/bench"
import { Closing } from "@/components/landing/closing"
import { Hero } from "@/components/landing/hero"
import { Method } from "@/components/landing/method"
import { Results } from "@/components/landing/results"
import { SandPage } from "@/components/landing/sand-page"
import { useTheme } from "@/components/theme/theme-provider"

/** At night the sand is brass and the plate is ink. */
const NIGHT: Ground = { name: "night", plate: "#0f1033", sand: "#ffc629" }

const holdsFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false

export function LandingPage() {
  const navigate = useNavigate()
  const { theme } = useTheme()
  // The page ends in the colour it starts in.
  const home = theme === "dark" ? NIGHT : BRASS
  const [over, setOver] = useState(false)
  const [take, setTake] = useState<Take | null>(null)

  const check = (file: File) => {
    setPendingClip(file)
    navigate("/query")
  }

  // A clip can be let go anywhere on the page.
  useEffect(() => {
    const hover = (event: DragEvent) => {
      if (!holdsFiles(event)) return
      event.preventDefault()
      setOver(true)
    }
    const leave = (event: DragEvent) => {
      if (!event.relatedTarget) setOver(false)
    }
    const drop = (event: DragEvent) => {
      setOver(false)
      // The drop zone at the end of the page handles its own.
      if (!holdsFiles(event) || event.defaultPrevented) return
      event.preventDefault()
      const file = event.dataTransfer?.files[0]
      if (!file) return
      if (!isAudioFile(file)) {
        toast.error("WaveID can't read that file. Use a WAV, MP3, M4A or AU.")
        return
      }
      setPendingClip(file)
      navigate("/query")
    }
    window.addEventListener("dragover", hover)
    window.addEventListener("dragleave", leave)
    window.addEventListener("drop", drop)
    return () => {
      window.removeEventListener("dragover", hover)
      window.removeEventListener("dragleave", leave)
      window.removeEventListener("drop", drop)
    }
  }, [navigate])

  return (
    <SandPage ground={home}>
      <main>
        <Hero home={home} />
        <Bench onTake={setTake} />
        <Method take={take} />
        <Results />
        <Closing home={home} onClip={check} />
      </main>
      {over && (
        <div className="pointer-events-none fixed inset-3 z-50 flex items-end rounded-xl border-4 border-dashed border-ink bg-brass/85 p-8 text-ink">
          <p className="display text-5xl sm:text-7xl">Let go to find songs</p>
        </div>
      )}
    </SandPage>
  )
}
