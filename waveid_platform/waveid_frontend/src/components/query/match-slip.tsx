import { useEffect, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { useReducedMotion } from "framer-motion"
import { Copy, Download, Send } from "lucide-react"
import { toast } from "sonner"

import { drawSlip } from "@/lib/draw-slip"
import { slipName, type Slip } from "@/lib/slip"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

/** How long the printer takes for a slip of the usual length, and at most. */
const PRINT_MS = 1900
const LONGEST_MS = 4200
/** Longer than a screen. */
const TALL = 1000

/** The song's colour runs over the page first. */
const AFTER_MS = 900

/** The finding on a slip of paper, printed once a check is over, to save or to send. */
export function MatchSlip({
  slip,
  text,
  fresh,
  className,
}: {
  /** Null while the check is still going. */
  slip: Slip | null
  /** The same finding in words, for those who can't see the picture. */
  text: string
  /** Prints it in front of the reader; a check that is opened again has its slip already. */
  fresh: boolean
  className?: string
}) {
  const reduced = useReducedMotion()
  const slot = useRef<HTMLDivElement>(null)
  const paper = useRef<HTMLDivElement>(null)
  const printed = useQuery({
    queryKey: ["match-slip", slip],
    queryFn: () => drawSlip(slip!),
    enabled: !!slip,
    // The names can arrive late; the slip stays out while it is drawn again.
    placeholderData: (before) => before,
    staleTime: Infinity,
    gcTime: 0,
    retry: false,
    networkMode: "always",
  })
  const picture = printed.data

  const [animate] = useState(fresh)
  const [done, setDone] = useState(!animate)
  const out = done || !!reduced
  const ready = !!picture
  const height = picture?.height ?? 0
  useEffect(() => {
    const sheet = paper.current
    if (!ready || out || !sheet || !slot.current) return
    let run: Animation | undefined
    let gone = false
    const from = performance.now() + AFTER_MS
    const print = async () => {
      // Unpacked before it moves, or it would stick at the start.
      await sheet
        .querySelector("img")
        ?.decode()
        .catch(() => undefined)
      if (gone) return
      run = sheet.animate([{ transform: "translateY(-100%)" }, { transform: "none" }], {
        duration: Math.min(LONGEST_MS, (PRINT_MS * height) / 640),
        delay: Math.max(0, from - performance.now()),
        // One steady feed that slows down at the end.
        easing: "cubic-bezier(0.35, 0.1, 0.3, 1)",
        fill: "both",
      })
      run.onfinish = () => setDone(true)
    }
    const look = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return
        look.disconnect()
        void print()
      },
      // Not until some of the paper can be seen as well.
      { rootMargin: "0px 0px -18% 0px" }
    )
    look.observe(slot.current)
    return () => {
      gone = true
      look.disconnect()
      run?.cancel()
    }
  }, [ready, out, height])

  // Ready before a button is pressed, but not while the paper moves.
  useEffect(() => {
    if (!picture || !out) return
    const timer = window.setTimeout(() => void picture.card().catch(() => undefined), 300)
    return () => window.clearTimeout(timer)
  }, [picture, out])

  const asFile = (card: Blob | string) =>
    new File([card], slipName(slip?.filename ?? ""), { type: "image/png" })
  const canSend = !!picture && !!navigator.canShare?.({ files: [asFile("")] })

  const save = async () => {
    if (!picture) return
    try {
      const file = asFile(await picture.card())
      const link = document.createElement("a")
      link.href = URL.createObjectURL(file)
      link.download = file.name
      link.click()
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
    } catch {
      toast.error("The slip couldn't be saved.")
    }
  }
  const send = async () => {
    if (!picture) return
    try {
      await navigator.share({ files: [asFile(await picture.card())], title: "Match slip" })
    } catch (error) {
      // Closing the list of apps isn't a failure.
      if ((error as Error).name !== "AbortError") toast.error("The slip couldn't be sent.")
    }
  }
  const copy = async () => {
    if (!picture) return
    try {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": picture.card() })])
      toast.success("Slip copied. Paste it into a message.")
    } catch {
      toast.error("Your browser blocked copying.")
    }
  }

  if (printed.isError) return null
  return (
    <section aria-label="Match slip" className={cn("mx-auto w-full max-w-84", className)}>
      <div
        ref={slot}
        className="relative z-10 h-4 rounded-full bg-secondary p-[5px] shadow-sm shadow-ink/20"
        aria-hidden="true"
      >
        <div className="h-full rounded-full bg-ink" />
      </div>
      {!slip && (
        <p className="mt-3 text-center text-sm text-muted-foreground">
          The match slip prints here when the scan is done.
        </p>
      )}
      {picture && (
        <>
          {/* The paper comes out of the middle of the slot. */}
          <div className="-mx-5 -mt-2 overflow-hidden px-7 pb-7">
            <div
              ref={paper}
              className="relative"
              style={out ? undefined : { transform: "translateY(-100%)", willChange: "transform" }}
            >
              {/* A plain box's shadow, inside the torn edges: one that follows them would be
                  worked out again for every frame. */}
              <div
                className="absolute inset-x-0 inset-y-2 shadow-lg shadow-ink/20"
                aria-hidden="true"
              />
              <img
                src={picture.paper}
                alt={text}
                width={picture.width}
                height={picture.height}
                className="relative block h-auto w-full"
              />
            </div>
          </div>
          <div
            className={cn(
              "flex flex-wrap justify-center gap-2",
              // The slip of a long set runs far down the page; the buttons stay in reach.
              height > TALL && "sticky bottom-20 z-10 md:bottom-4"
            )}
          >
            <Button onClick={() => void save()}>
              <Download />
              Save slip
            </Button>
            {canSend ? (
              <Button variant="outline" className="bg-background" onClick={() => void send()}>
                <Send />
                Send
              </Button>
            ) : (
              <Button variant="outline" className="bg-background" onClick={() => void copy()}>
                <Copy />
                Copy picture
              </Button>
            )}
          </div>
        </>
      )}
    </section>
  )
}
