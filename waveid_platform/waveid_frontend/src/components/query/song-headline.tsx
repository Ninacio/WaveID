import { useLayoutEffect, useRef } from "react"
import { Link } from "react-router-dom"
import { motion, useReducedMotion } from "framer-motion"

import { groundFor } from "@/lib/chladni"
import type { NamedSong } from "@/lib/songs"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { Vinyl } from "@/components/lab/vinyl"
import { cn } from "@/lib/utils"

/** Long names are set smaller, so that they stay beside their sleeve. */
function size(name: string) {
  const longest = Math.max(...name.split(/\s+/).map((word) => word.length))
  if (name.length > 34 || longest > 14) return "text-3xl sm:text-4xl"
  if (name.length > 14 || longest > 9) return "text-4xl sm:text-5xl"
  return "text-5xl sm:text-6xl lg:text-7xl"
}

/** A song that was found: its sleeve, with its name beside it. */
export function SongHeadline({
  id,
  song,
  word,
  spinning,
  strikes,
  heading,
  onSleeve,
  children,
}: {
  id: string
  song: NamedSong
  /** How sure it is, such as "Found". */
  word: string
  spinning: boolean
  /** Its name swings once: it has just been found. */
  strikes?: boolean
  /** Makes the name the page's heading; without it, this is only for show. */
  heading?: React.Ref<HTMLHeadingElement>
  /** Gets the empty sleeve's figure before it is seen, for sand to land on. */
  onSleeve?: (id: string, figure: HTMLElement) => void
  children?: React.ReactNode
}) {
  const reduced = useReducedMotion() ?? false
  const sleeve = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const figure = sleeve.current?.querySelector("canvas")
    if (figure) onSleeve?.(id, figure)
  }, [id, onSleeve])
  const name = (
    <SoundLines playing={spinning} strikes={strikes}>
      {song.name}
    </SoundLines>
  )
  const Name = heading ? "h1" : "p"
  return (
    <div className="flex flex-col gap-x-14 gap-y-6 sm:flex-row sm:items-center">
      <div ref={sleeve} className="relative w-32 shrink-0 sm:w-44" aria-hidden="true">
        <motion.div
          className="absolute inset-[4%]"
          initial={{ x: reduced ? "26%" : "0%" }}
          animate={{ x: "26%" }}
          transition={{ duration: 0.7, delay: 0.25, ease: [0.16, 1, 0.3, 1] }}
        >
          <Vinyl color={groundFor(id).plate} spinning={spinning} />
        </motion.div>
        <Print id={id} resolution={240} className="w-full shadow-xl shadow-ink/30" />
      </div>
      <div className="min-w-0 space-y-3">
        <Name ref={heading} tabIndex={heading ? -1 : undefined} className="outline-none">
          <span className="block text-xl font-medium">{word} </span>
          <span className={cn("display mt-2 block wrap-anywhere", size(song.name))}>
            {heading ? (
              <Link
                to={`/catalogue/${id}`}
                className="block w-fit max-w-full decoration-4 underline-offset-8 hover:underline"
              >
                {name}
              </Link>
            ) : (
              name
            )}
          </span>
        </Name>
        {song.artist && <p className="text-xl font-semibold wrap-anywhere">{song.artist}</p>}
        {children}
      </div>
    </div>
  )
}
