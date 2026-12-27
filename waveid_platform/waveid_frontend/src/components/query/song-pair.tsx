import { Drum, MicVocal } from "lucide-react"
import { Link } from "react-router-dom"
import { motion, useReducedMotion } from "framer-motion"

import type { MixSection } from "@/lib/api"
import { groundFor } from "@/lib/chladni"
import { rolesIn, type Pair } from "@/lib/pairs"
import type { NamedSong } from "@/lib/songs"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { Vinyl } from "@/components/lab/vinyl"
import { cn } from "@/lib/utils"

const ROLE = {
  vocals: { icon: MicVocal, word: "Vocals" },
  beat: { icon: Drum, word: "Beat" },
}

/** Two names stand side by side, so they are smaller than one by itself, and small enough that
 * the longest word stays whole. */
function size(names: string[]) {
  const word = Math.max(...names.flatMap((name) => name.split(/\s+/)).map((w) => w.length))
  const length = Math.max(...names.map((name) => name.length))
  if (word > 11 || length > 40) return "text-lg sm:text-2xl"
  if (word > 9 || length > 26) return "text-xl sm:text-3xl"
  if (word > 7 || length > 14) return "text-2xl sm:text-4xl"
  return "text-3xl sm:text-5xl"
}

/** Two songs that are mixed together: their sleeves with one record between them, half in the
 * colour of each. */
export function SongPair({
  pair,
  nameOf,
  spinning,
  heading,
  children,
}: {
  pair: Pair
  nameOf: (song: MixSection) => NamedSong
  spinning: boolean
  /** Makes the names the page's heading; without it, this is only for show. */
  heading?: React.Ref<HTMLHeadingElement>
  children?: React.ReactNode
}) {
  const reduced = useReducedMotion() ?? false
  const [left, right] = pair.songs
  const roles = rolesIn(pair)
  const type = size(pair.songs.map((song) => nameOf(song).name))
  const settle = { duration: 0.8, ease: [0.16, 1, 0.3, 1] as const }
  const Names = heading ? "h1" : "div"
  return (
    <div className="space-y-5">
      <p className="text-xl font-medium">Mixed together</p>
      <div className="relative w-fit" aria-hidden="true">
        <div className="flex gap-14 sm:gap-20">
          {pair.songs.map(({ track_id }, side) => (
            <motion.div
              key={track_id}
              className="relative z-10 w-26 sm:w-36"
              initial={reduced ? false : { x: side ? 90 : -30, opacity: 0 }}
              animate={{ x: 0, opacity: 1 }}
              transition={settle}
            >
              <Print id={track_id} resolution={200} className="w-full shadow-xl shadow-ink/30" />
            </motion.div>
          ))}
        </div>
        <motion.div
          className="absolute inset-y-[4%] left-1/2 aspect-square -translate-x-1/2"
          initial={reduced ? false : { scale: 0.6 }}
          animate={{ scale: 1 }}
          transition={{ ...settle, delay: 0.15 }}
        >
          <Vinyl
            color={groundFor(left.track_id).plate}
            second={groundFor(right.track_id).plate}
            spinning={spinning}
          />
        </motion.div>
      </div>
      <Names
        ref={heading}
        tabIndex={heading ? -1 : undefined}
        className="grid max-w-xl grid-cols-2 gap-x-6 outline-none sm:gap-x-10"
      >
        {pair.songs.map((song, side) => {
          const { name, artist } = nameOf(song)
          const role = roles[side]
          const { icon: Icon, word } = role ? ROLE[role] : { icon: null, word: "" }
          const lines = <SoundLines playing={spinning}>{name}</SoundLines>
          return (
            <span key={song.track_id} className="block min-w-0">
              {side > 0 && <span className="sr-only"> mixed with </span>}
              {Icon && (
                <span className="flex items-center gap-2 text-lg font-medium">
                  <Icon className="size-5" aria-hidden="true" />
                  {word}{" "}
                </span>
              )}
              <span className={cn("display mt-1.5 block wrap-anywhere", type)}>
                {heading ? (
                  <Link
                    to={`/catalogue/${song.track_id}`}
                    className="block w-fit max-w-full decoration-4 underline-offset-8 hover:underline"
                  >
                    {lines}
                  </Link>
                ) : (
                  lines
                )}
              </span>
              {artist && (
                <span className="mt-2 block text-lg font-semibold wrap-anywhere">{artist}</span>
              )}
            </span>
          )
        })}
      </Names>
      {children}
    </div>
  )
}
