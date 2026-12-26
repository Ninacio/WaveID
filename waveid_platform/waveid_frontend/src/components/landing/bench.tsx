import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { motion, useInView } from "framer-motion"
import { Pause, Play, Shuffle } from "lucide-react"

import { audioContext, audioOutput } from "@/lib/audio"
import {
  CLIP_SECONDS,
  even,
  MATCH,
  MAYBE,
  RATE,
  songSeconds,
  type Bend,
  type BenchResult,
  type Found,
  type Picture,
  type Song,
} from "@/lib/bench"
import { bendAndMatch, songPictures } from "@/lib/bench-client"
import { benchSongs, PART_SECONDS, SONGS } from "@/lib/bench-songs"
import { changesText, shiftText, speedText } from "@/lib/bend-text"
import { COBALT, HOUSE_FIGURE } from "@/lib/chladni"
import { formatDuration } from "@/lib/format"
import type { Drawing } from "@/lib/page-sand"
import { ACCENT, pictureImage, SHAPE, within } from "@/lib/sand-shapes"
import { stopShow } from "@/lib/showcase"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { WaveSlider } from "@/components/lab/wave-slider"
import { useStation } from "@/components/landing/sand-page"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

const INKS = { ground: COBALT, shape: "#ffffff", accent: "#ffc629", loose: "#ffffff" }
const FIRST_BEND: Bend = { speed: 1.12, shift: 3, noise: 0.2 }
const SETTLE = { type: "spring", stiffness: 170, damping: 24 } as const

const noiseText = (noise: number) =>
  noise === 0 ? "None" : `${Math.round(noise * 100)}% of the sound`

function verdict(found: Found, songs: Song[], real: number) {
  const { name, start } = songs[found.song]
  if (found.fit < MAYBE) {
    return {
      title: "No clear match",
      detail: "None of the songs fits well enough, so it names none of them.",
    }
  }
  if (found.song !== real) {
    return {
      title: `Maybe ${name}`,
      detail: "Wrong, but close enough to be worth a listen. That is what a maybe is for.",
    }
  }
  const changes = changesText(found.speed, found.shift)
  const how = changes ? `, ${changes}` : ", at its own speed and pitch"
  return {
    title: found.fit < MATCH ? `Maybe ${name}` : `It's ${name}`,
    detail: `The clip starts at ${formatDuration(start + found.from)} in the song${how}.`,
  }
}

type Source = "clip" | "original"

/** Loops whichever version was picked. The clip and its original hold the same music, so a
 * change from one to the other, or to a new bend, goes on from the same moment. */
function useLoop() {
  const node = useRef<{
    source: AudioBufferSourceNode
    gain: GainNode
    /** Context time at which it was at its start, and how long it lasts. */
    zero: number
    seconds: number
  } | null>(null)
  const [playing, setPlaying] = useState<Source | null>(null)

  /** How far through it is, 0 to 1. */
  const share = useCallback(() => {
    if (!node.current) return null
    const { zero, seconds } = node.current
    const context = audioContext()
    const past = (context.currentTime - (context.outputLatency || 0) - zero) / seconds
    return past - Math.floor(past)
  }, [])

  const silence = useCallback(() => {
    const old = node.current
    node.current = null
    if (!old) return
    const now = audioContext().currentTime
    old.gain.gain.setTargetAtTime(0, now, 0.03)
    old.source.stop(now + 0.2)
  }, [])

  const sound = useCallback(
    (samples: Float32Array<ArrayBuffer>) => {
      const at = share() ?? 0
      silence()
      const context = audioContext()
      void context.resume()
      const buffer = context.createBuffer(1, samples.length, RATE)
      buffer.copyToChannel(samples, 0)
      const source = context.createBufferSource()
      const gain = context.createGain()
      const seconds = buffer.duration
      source.buffer = buffer
      source.loop = true
      gain.gain.setValueAtTime(0, context.currentTime)
      gain.gain.linearRampToValueAtTime(1.1, context.currentTime + 0.05)
      source.connect(gain).connect(audioOutput())
      source.start(0, at * seconds)
      node.current = { source, gain, zero: context.currentTime - at * seconds, seconds }
    },
    [silence, share]
  )

  useEffect(() => silence, [silence])
  return { playing, setPlaying, sound, silence, share }
}

/** A line that runs along with the sound, between two shares of the width. */
function Playhead({
  share,
  from = 0,
  to = 1,
}: {
  share: () => number | null
  from?: number
  to?: number
}) {
  const line = useRef<HTMLSpanElement>(null)
  useEffect(() => {
    let frame = 0
    const move = () => {
      frame = requestAnimationFrame(move)
      const at = share()
      if (!line.current) return
      line.current.style.opacity = at === null ? "0" : "1"
      line.current.style.left = `${(from + (to - from) * (at ?? 0)) * 100}%`
    }
    move()
    return () => cancelAnimationFrame(frame)
  }, [share, from, to])
  return (
    <span
      ref={line}
      className="absolute -inset-y-1 w-1 -translate-x-1/2 rounded-full bg-current"
      aria-hidden="true"
    />
  )
}

/** A bend that was tried on a song, and what came of it. */
export interface Take {
  song: Song
  /** The song that fitted best, which isn't always the right one. */
  best: Song
  result: BenchResult
}

export function Bench({ onTake }: { onTake: (take: Take) => void }) {
  const section = useRef<HTMLElement>(null)
  const place = useRef<HTMLDivElement>(null)
  const near = useInView(section, { once: true, margin: "600px" })
  const visible = useInView(section)
  const [songs, setSongs] = useState<Song[] | null>(null)
  const [song, setSong] = useState(0)
  const [bend, setBend] = useState(FIRST_BEND)
  const [pictures, setPictures] = useState<Picture[] | null>(null)
  const [result, setResult] = useState<(BenchResult & { real: number }) | null>(null)
  const { playing, setPlaying, sound, silence, share } = useLoop()

  useEffect(() => {
    if (!near) return
    void benchSongs().then(setSongs)
    void songPictures().then(setPictures)
  }, [near])

  // Bending is quicker than matching: wait for the hand to pause, drop stale answers.
  useEffect(() => {
    if (!near) return
    let stale = false
    const timer = window.setTimeout(() => {
      void bendAndMatch(song, bend).then((next) => {
        if (!stale) setResult({ ...next, real: song })
      })
    }, 60)
    return () => {
      stale = true
      window.clearTimeout(timer)
    }
  }, [near, song, bend])

  // The rest of the page tells the story of the same clip.
  useEffect(() => {
    if (result && songs)
      onTake({ song: songs[result.real], best: songs[result.found.song], result })
  }, [result, songs, onTake])

  // Play what was picked, again whenever the clip changes, and never off screen.
  useEffect(() => {
    if (!result || !songs || !playing || !visible) return silence()
    if (playing === "clip") return sound(result.samples)
    const { found } = result
    const from = Math.round(found.from * RATE)
    const { samples } = songs[found.song]
    sound(even(samples.slice(from, from + Math.round(CLIP_SECONDS * found.speed * RATE))))
  }, [result, songs, playing, visible, sound, silence])

  // The songs' names can be read while their sound is still loading.
  const listed = songs ?? SONGS
  const lengths = listed.map((_, i) => (songs ? songSeconds(songs[i]) : PART_SECONDS))
  // All songs share one time scale, so the clip's width can be compared with them.
  const span = Math.max(...lengths)
  const found = songs ? result?.found : undefined
  const sure = found && found.fit >= MAYBE
  const said = found && songs && result && verdict(found, songs, result.real)
  const middle = sure ? (found.from + (CLIP_SECONDS * found.speed) / 2) / span : 0.5
  const clipLeft = Math.min(1 - CLIP_SECONDS / span, Math.max(0, middle - CLIP_SECONDS / span / 2))
  const order = listed
    .map((_, index) => index)
    .sort((a, b) => (found ? found.fits[b] - found.fits[a] : a - b))
  const top = [clipLeft, clipLeft + CLIP_SECONDS / span].map((share) => share * 100)
  const bottom = sure
    ? [found.from / span, (found.from + CLIP_SECONDS * found.speed) / span].map((s) => s * 100)
    : top

  // The sand is the clip on top, and every song below it. What was found is in the clip's colour.
  const draw = useMemo<Drawing>(
    () => (context, width) => {
      const holder = place.current
      if (!holder) return
      const row = (name: string) => {
        const element = holder.querySelector<HTMLElement>(`[data-row="${name}"]`)
        return element && within(element, holder)
      }
      const clip = row("clip")
      if (result && clip) {
        const image = pictureImage(result.clip, ACCENT)
        const wide = (CLIP_SECONDS / span) * width
        context.drawImage(image, clipLeft * width, clip.y, wide, clip.height)
      }
      pictures?.forEach((picture, index) => {
        const at = row(String(index))
        if (!at) return
        const winner = sure && found?.song === index
        context.globalAlpha = winner ? 0.8 : 0.3
        context.drawImage(pictureImage(picture, SHAPE), at.x, at.y, at.width, at.height)
        if (!winner) return
        const from = (found.from / span) * width
        const long = ((CLIP_SECONDS * found.speed) / span) * width
        context.save()
        context.beginPath()
        context.rect(from, at.y, long, at.height)
        context.clip()
        context.clearRect(from, at.y, long, at.height)
        context.globalAlpha = 1
        context.drawImage(pictureImage(picture, ACCENT), at.x, at.y, at.width, at.height)
        context.restore()
      })
    },
    [result, pictures, found, sure, span, clipLeft]
  )
  useStation({
    place,
    when: section,
    draw,
    inks: INKS,
    figure: HOUSE_FIGURE,
    density: 0.4,
    agitation: 0,
    blur: 0,
  })

  const toggle = (source: Source) => {
    stopShow()
    setPlaying((now) => (now === source ? null : source))
  }

  return (
    <section ref={section} id="bend">
      <div className="mx-auto max-w-7xl px-5 py-20 sm:px-8 lg:py-28">
        <div className="grid gap-x-16 gap-y-5 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:items-end">
          <h2 data-clear className="display text-5xl sm:text-7xl">
            <SoundLines strikes>Bend a song until it breaks</SoundLines>
          </h2>
          <p data-clear className="max-w-xl text-lg">
            Change a three-second clip and watch it get found again. This is a small version of
            WaveID&apos;s audio check, running in your browser on part of each song.
          </p>
        </div>

        <div className="mt-14 grid gap-12 lg:grid-cols-[20rem_minmax(0,1fr)] lg:gap-16">
          <div data-clear className="space-y-8">
            <fieldset>
              <legend className="font-medium">Cut the clip from</legend>
              <div className="mt-3 grid grid-cols-2 gap-2">
                {listed.map(({ name, artist, ground }, index) => (
                  <label
                    key={name}
                    className={cn(
                      "flex cursor-pointer items-center gap-2.5 rounded-lg p-2 transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ring",
                      index === song
                        ? "bg-primary text-primary-foreground"
                        : "bg-secondary hover:bg-secondary/70"
                    )}
                  >
                    <input
                      type="radio"
                      name="bench-song"
                      className="sr-only"
                      checked={index === song}
                      onChange={() => setSong(index)}
                    />
                    <Print id={songs?.[index].id ?? name} ground={ground} className="w-10" />
                    <span className="min-w-0 leading-tight">
                      <span className="block font-semibold">{name}</span>
                      {artist && <span className="block text-sm">{artist}</span>}
                    </span>
                  </label>
                ))}
              </div>
            </fieldset>
            <WaveSlider
              label="Speed"
              value={bend.speed}
              min={0.8}
              max={1.25}
              step={0.01}
              origin={1}
              display={speedText(bend.speed)}
              onChange={(speed) => setBend({ ...bend, speed })}
            />
            <WaveSlider
              label="Pitch"
              value={bend.shift}
              min={-6}
              max={6}
              step={1}
              origin={0}
              display={shiftText(bend.shift)}
              onChange={(shift) => setBend({ ...bend, shift })}
            />
            <WaveSlider
              label="Noise"
              value={bend.noise}
              min={0}
              max={0.9}
              step={0.05}
              display={noiseText(bend.noise)}
              onChange={(noise) => setBend({ ...bend, noise })}
            />
            <div className="flex flex-wrap gap-2">
              <Button onClick={() => toggle("clip")} aria-pressed={playing === "clip"}>
                {playing === "clip" ? <Pause /> : <Play />}
                {playing === "clip" ? "Stop" : "Play the clip"}
              </Button>
              <Button
                variant="secondary"
                onClick={() =>
                  setBend({
                    speed: 0.8 + Math.round(Math.random() * 45) / 100,
                    shift: Math.round(Math.random() * 12) - 6,
                    noise: Math.round(Math.random() * 12) / 20,
                  })
                }
              >
                <Shuffle />
                Bend it for me
              </Button>
            </div>
          </div>

          <div className="min-w-0">
            <div data-clear className="min-h-32 sm:min-h-36" aria-live="polite">
              {said ? (
                <>
                  <p key={said.title} className="display swap-in text-4xl sm:text-6xl">
                    <SoundLines playing={playing === "clip"}>{said.title}</SoundLines>
                  </p>
                  <p className="mt-3 text-lg">{said.detail}</p>
                </>
              ) : (
                <p className="display text-4xl sm:text-6xl">Listening</p>
              )}
            </div>

            <div ref={place} className="relative mt-4">
              <div data-row="clip" className="h-28 sm:h-32">
                <motion.div
                  className="relative h-full"
                  style={{ width: `${(CLIP_SECONDS / span) * 100}%` }}
                  initial={false}
                  animate={{ marginLeft: `${clipLeft * 100}%` }}
                  transition={SETTLE}
                >
                  {playing === "clip" && <Playhead share={share} />}
                </motion.div>
              </div>
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="block h-12 w-full"
                aria-hidden="true"
              >
                <motion.path
                  initial={false}
                  animate={{
                    d: `M${top[0]} 0L${top[1]} 0L${bottom[1]} 100L${bottom[0]} 100Z`,
                    opacity: sure ? 0.22 : 0,
                  }}
                  transition={SETTLE}
                  fill="currentColor"
                />
              </svg>
              <ol className="space-y-3">
                {order.map((index, rank) => {
                  const fit = found ? Math.max(0, found.fits[index]) : 0
                  const winner = rank === 0 && sure
                  const wide = lengths[index] / span
                  const lit: [number, number] | undefined = winner
                    ? [
                        found.from / span / wide,
                        (found.from + CLIP_SECONDS * found.speed) / span / wide,
                      ]
                    : undefined
                  return (
                    <motion.li key={index} layout transition={SETTLE}>
                      <div
                        data-row={index}
                        className="relative h-20"
                        style={{ width: `${wide * 100}%` }}
                      >
                        {lit && playing && <Playhead share={share} from={lit[0]} to={lit[1]} />}
                      </div>
                      <div data-clear className="mt-1.5 flex items-center gap-3 text-sm">
                        <span className="w-24 font-semibold">{listed[index].name}</span>
                        <span
                          className="h-1.5 flex-1 overflow-hidden rounded-full bg-secondary"
                          aria-hidden="true"
                        >
                          <motion.span
                            className={cn(
                              "block h-full origin-left rounded-full bg-primary transition-opacity",
                              !winner && "opacity-60"
                            )}
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: fit }}
                            transition={SETTLE}
                          />
                        </span>
                        <span className="w-16 text-right">Fit {fit.toFixed(2)}</span>
                      </div>
                    </motion.li>
                  )
                })}
              </ol>
            </div>
            <div data-clear className="mt-6 flex flex-wrap items-center gap-x-6 gap-y-3">
              <Button
                variant="secondary"
                onClick={() => toggle("original")}
                disabled={!sure && playing !== "original"}
                aria-pressed={playing === "original"}
              >
                {playing === "original" ? <Pause /> : <Play />}
                {playing === "original" ? "Stop" : "Play the original"}
              </Button>
              <p className="max-w-md text-sm">
                A fit of 0.55 or more is a match and 0.45 or more is a maybe, the app&apos;s own
                cut-offs for clips this long.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  )
}
