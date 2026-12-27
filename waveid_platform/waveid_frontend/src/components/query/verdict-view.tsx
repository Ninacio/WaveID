import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { Copy, Globe } from "lucide-react"
import { Link } from "react-router-dom"

import { getCatalogue, type MixResponse, type MixSection, type QueryResponse } from "@/lib/api"
import { audioLevel } from "@/lib/audio"
import { figureFor, groundFor } from "@/lib/chladni"
import { flySand, outOfView, type SandSource } from "@/lib/flying-sand"
import { count } from "@/lib/format"
import { heardInMix, heardWith, moodFor } from "@/lib/heard"
import type { Mood } from "@/lib/listener"
import { useMixScan } from "@/lib/mix-scan"
import { groundBeside, onPlate } from "@/lib/on-plate"
import { longest, mixWords, pairsIn } from "@/lib/pairs"
import { matchPart, placesOf, withinTrack } from "@/lib/parts"
import { useStillSand } from "@/lib/preferences"
import { useClipTempo } from "@/lib/use-clip-tempo"
import { useWide } from "@/lib/use-wide"
import { useFinds } from "@/lib/use-finds"
import { useListenAlong, useListening } from "@/lib/use-listen-along"
import { resultText } from "@/lib/result-text"
import { MIX_SECONDS, SET_SECONDS } from "@/lib/scan-length"
import { clipOutline, makeSlip, toBars } from "@/lib/slip"
import { useSongNames } from "@/lib/songs"
import { useTabIcon } from "@/lib/tab-icon"
import { formatTime, headline, reasons, startTimes } from "@/lib/verdict"
import { Print } from "@/components/lab/print"
import { SoundLines } from "@/components/lab/sound-lines"
import { ComparePlayer, type Span } from "@/components/query/compare-player"
import { ListenButton } from "@/components/query/listen-button"
import { MatchSlip } from "@/components/query/match-slip"
import { MixSongs } from "@/components/query/mix-songs"
import { SongHeadline } from "@/components/query/song-headline"
import { SongPair } from "@/components/query/song-pair"
import { Stage } from "@/components/query/stage"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

/** `loose` is how restless the sand stays: a sure match lies still on its figure. */
const LEVEL = {
  high: { bars: 3, label: "High confidence", tone: "text-signal", legend: "Green", loose: 0 },
  medium: {
    bars: 2,
    label: "Medium confidence",
    tone: "text-accent",
    legend: "Orange",
    loose: 0.5,
  },
  low: {
    bars: 1,
    label: "Low confidence",
    tone: "text-muted-foreground",
    legend: "Darker",
    loose: 0.92,
  },
}

/** What the page says about a song the scan has just turned up. */
const FIND = { high: "Found", medium: "Sounds like", low: "Might be" }

/** And about one that plays with the song before it. */
const MIXED = { high: "Mixed with", medium: "Probably mixed with", low: "Might be mixed with" }

const NONE: MixSection[] = []
const NOTHING = { sections: NONE }

/** How long the sand tries one song's figure before the next. */
const TRY_MS = 6000

/** A song has ended once the scan has heard this much after it. */
const PASSED_SECONDS = 8

export function VerdictView({
  result,
  file,
  saved,
  when,
  fresh,
  onScan,
  onRescan,
  onReset,
  onCopy,
  onSearchGlobal,
}: {
  /** Null while the clip as a whole is still being compared. */
  result: QueryResponse | null
  /** Empty if the clip is no longer kept. */
  file: File
  /** The scan of a check that is being looked at again; it isn't repeated. */
  saved?: MixResponse
  /** When the clip was checked, if that is known. */
  when?: number
  /** Whether it has just been checked, rather than opened again. */
  fresh: boolean
  /** Gets what the scan has found, at each step. */
  onScan?: (mix: MixResponse) => void
  /** Scans the clip afresh. */
  onRescan?: () => void
  onReset: () => void
  onCopy: (text: string) => void
  onSearchGlobal: () => void
}) {
  const still = useStillSand()
  const hero = useRef<HTMLDivElement>(null)
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    window.scrollTo({ top: 0 })
    heading.current?.focus({ preventScroll: true })
  }, [result])

  const [playing, setPlaying] = useState<string | null>(null)
  const [top, ...others] = result?.matches ?? []
  const duration = result?.query_duration ?? 0
  const scan = useMixScan(file, result, saved, onScan)
  // A clip holding several songs has no single verdict: the list is the answer.
  const scanned = scan.data ?? scan.progress
  const songs = new Set(scanned?.sections.map((s) => s.track_id)).size
  // So is one song clearly heard within a clip that doesn't match as a whole.
  const isMix =
    !!scan.data &&
    (songs >= 2 ||
      (result?.confidence_label === "low" &&
        scan.data.sections.some((s) => s.confidence_label !== "low")))
  // Until the scan ends, a weak verdict on the whole clip would only mislead, and so
  // would any verdict once a second song has turned up.
  const listening =
    !result || (scan.isFetching && !scan.data && (result.confidence_label !== "high" || songs >= 2))
  const noVerdict = isMix || listening
  // The avatar's sand carries each find to its place, once.
  const avatar = useRef<SandSource>(null)
  const landed = useRef(new Set<string>())
  const toSleeve = useCallback((id: string, to: HTMLElement) => {
    if (!avatar.current || landed.current.has(id)) return
    landed.current.add(id)
    // The page has turned the plate's colour, so only the other one would show.
    flySand({ from: avatar.current, to, id, as: "figure", plain: 0 })
  }, [])
  const toList = useCallback(
    (id: string, block: HTMLElement | null, figure: HTMLElement | null) => {
      const from = avatar.current
      if (!from) return
      // What is just below the window still gets sand: it shows where to look.
      const near = (to: HTMLElement) => outOfView(to) < window.innerHeight / 2
      if (block && near(block)) flySand({ from, to: block, id, as: "block", plain: 0.6 })
      if (figure && near(figure)) flySand({ from, to: figure, id, as: "figure", plain: 0.4 })
    },
    []
  )
  const flies = fresh && !still
  const usualBpm = useClipTempo(file, scanned?.heard, duration)

  const player = useListenAlong(file, !saved)
  const source = useListening(player, "source") ?? null
  const heardBpm = useListening(player, "bpm")
  const bpm = heardBpm === undefined ? usualBpm : heardBpm
  const latest = useRef(scanned)
  const scanning = useRef(scan.isFetching)
  useEffect(() => {
    latest.current = scanned
    scanning.current = scan.isFetching
  }, [scanned, scan.isFetching])
  // The sound stays with the clip for a song that only might be there.
  const play = useCallback(
    (found: MixSection, more: () => boolean = () => false) => {
      if (!player || found.confidence_label === "low") return Promise.resolve()
      // The section grows for as long as the scan hears the song.
      const now = () =>
        latest.current?.sections.find((s) => {
          return s.track_id === found.track_id && Math.abs(s.query_start - found.query_start) < 6
        }) ?? found
      return player.reveal({
        track_id: found.track_id,
        places: () => placesOf(now()),
        whole: () =>
          !scanning.current || (latest.current?.heard ?? 0) > now().query_end + PASSED_SECONDS,
        checked: () => !scanning.current,
        waiting: more,
        semitones: found.semitones,
      })
    },
    [player]
  )
  const moment = useFinds((noVerdict && scanned) || NOTHING, play)
  // The song in the headline: the one before stays while the listener notices another.
  const find =
    moment && (moment.step === "notice" ? (moment.pair?.songs[0] ?? null) : moment.song)
  const pairs = useMemo(() => (scanned ? pairsIn(scanned) : []), [scanned])
  // A clip of two songs mixed together ends on both.
  const ending = isMix && songs === 2 ? longest(pairs) : null
  let pair = moment ? null : ending
  if (moment?.step === "both" && moment.pair) {
    // Who gives the beat can become clear while they are shown.
    const { songs } = moment.pair
    const now = pairs.find((p) => p.songs.every((s) => songs.some((t) => t.track_id === s.track_id)))
    pair = now ? { ...now, songs } : moment.pair
  }
  const label = result?.confidence_label ?? "low"
  const level = LEVEL[label] ?? LEVEL.low

  const { data: catalogue } = useQuery({ queryKey: ["catalogue"], queryFn: getCatalogue })
  const trying = listening && !find
  const [turn, setTurn] = useState(0)
  useEffect(() => {
    if (!trying || still) return
    const timer = window.setInterval(() => setTurn((now) => now + 1), TRY_MS)
    return () => window.clearInterval(timer)
  }, [trying, still])
  const candidate = catalogue?.length ? catalogue[turn % catalogue.length].track_id : file.name

  // A sure answer keeps its song's colour; the page is plain for anything less.
  const settled = !noVerdict && top && result?.confidence_label === "high" ? top : null
  const coloured = pair?.songs[0] ?? find ?? settled
  // A long clip may hold other songs too, so its original waits for the whole scan.
  const final = scan.isFetching ? null : settled
  const part = scan.data?.sections.find((s) => s.track_id === final?.track_id)
  useEffect(() => {
    if (!player || !final) return
    const { position } = final
    if (part) void play(part)
    else if (position) {
      const place = withinTrack({
        from: 0,
        to: duration,
        start: position.start,
        rate: position.rate,
        fit: final.fit ?? 1,
      })
      void player.reveal({
        track_id: final.track_id,
        places: () => [place],
        whole: () => true,
        checked: () => true,
        waiting: () => false,
        semitones: position.semitones,
      })
    }
  }, [player, play, final, part, duration])
  const checking = listening || !!moment
  const sounding = checking || scan.isFetching
  const heard = scanned?.heard ?? 0
  useEffect(() => {
    if (!player) return
    player.heard = heard
    player.setActive(sounding)
  }, [player, heard, sounding])
  const compare = useCallback(
    (id: string, on: boolean) => {
      setPlaying((now) => (on ? id : now === id ? null : now))
      if (on) player?.stop()
    },
    [player]
  )
  const players = useMemo(() => ({ now: playing, set: compare }), [playing, compare])
  const whole = useMemo(() => {
    if (!top) return null
    const part = matchPart(top, duration)
    const spans = top.segments.map((s): Span => [
      s.query_start - part.from,
      s.query_end - part.from,
    ])
    return { part, spans }
  }, [top, duration])
  const ground = coloured ? groundFor(coloured.track_id) : null
  const besideId = pair?.songs[1].track_id
  const beside = useMemo(
    () => (ground && besideId ? groundBeside(groundFor(besideId), ground) : null),
    [ground, besideId]
  )
  const wide = useWide()
  const shown = coloured ?? (top && !noVerdict ? top : null)
  // Its headphones show what the avatar hears: the song being tried, then the one found. A
  // weak match isn't an answer, so they keep the clip's own figure.
  const sections = scanned?.sections ?? NONE
  let worn = [file.name]
  const both = pair ?? moment?.pair
  if (both) worn = both.songs.map((s) => s.track_id)
  else if (find) worn = [find.track_id]
  else if (listening) worn = [candidate]
  else if (isMix) worn = heardInMix(sections)
  else if (top && label !== "low") worn = part ? heardWith(part, sections) : [top.track_id]
  const [left, right = left] = worn
  let mood: Mood = "listening"
  if (pair) mood = moodFor(pair.songs)
  else if (find) mood = moodFor([find])
  else if (isMix) mood = moodFor(sections)
  else if (!listening) mood = label === "low" ? "nothing" : moodFor([{ confidence_label: label }])
  const times = top ? startTimes(top) : []
  const where = times.length > 0 && (
    <span className="font-semibold text-foreground">{new Intl.ListFormat("en").format(times)}</span>
  )
  const nameSong = useSongNames()
  const over = !!result && !scan.isFetching
  useTabIcon(!over)
  const scanOutline = scan.data?.outline
  const { data: clipBars } = useQuery({
    queryKey: ["clip-outline", file.name, file.size, file.lastModified],
    queryFn: () => clipOutline(file, duration),
    enabled: over && !scanOutline?.length,
    staleTime: Infinity,
    gcTime: 0,
    networkMode: "always",
  })
  const outline = useMemo(
    () => (scanOutline?.length ? toBars(scanOutline) : clipBars),
    [scanOutline, clipBars]
  )
  const slip = useMemo(
    () =>
      over && outline !== undefined && catalogue
        ? makeSlip({
            filename: file.name,
            when,
            result,
            scan: scan.data,
            several: isMix,
            outline,
            nameSong,
          })
        : null,
    [over, outline, catalogue, file.name, when, result, scan.data, isMix, nameSong]
  )
  const words = result ? resultText(file.name, result, scanned, noVerdict, nameSong) : ""
  /** The song in the headline. A weak match isn't one: it would read as an answer. */
  const named = !noVerdict && top && label !== "low" ? top : null
  const sure = top && !noVerdict && (
    <div className={cn("flex items-center gap-2.5 text-lg font-semibold", level.tone)}>
      <span className="flex gap-[3px]" aria-hidden="true">
        {[1, 2, 3].map((bar) => (
          <span
            key={bar}
            className={cn("h-2.5 w-6 rounded-full", bar <= level.bars ? "bg-current" : "bg-border")}
          />
        ))}
      </span>
      {level.label}
    </div>
  )

  return (
    <div>
      <div ref={hero} style={onPlate(ground)}>
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <span data-clear className="min-w-0 truncate text-muted-foreground">
            {file.name}
          </span>
          {result && (
            <div data-clear className="flex items-center gap-1">
              <Button
                // Filled where it lies across both songs' colours.
                variant={beside ? "secondary" : "ghost"}
                size="sm"
                onClick={() => onCopy(words)}
              >
                <Copy />
                Copy result
              </Button>
              <Button
                variant="secondary"
                size="sm"
                // It lies on the second song's side of the page.
                style={wide ? onPlate(beside) : undefined}
                onClick={onReset}
              >
                Check another clip
              </Button>
            </div>
          )}
        </div>

        <div className="grid items-center gap-x-8 gap-y-4 pt-4 pb-10 md:grid-cols-[minmax(0,1fr)_minmax(0,24rem)] lg:grid-cols-[minmax(0,1fr)_minmax(0,28rem)] lg:gap-x-14">
          {/* Both share one cell, so the page doesn't jump when a song turns up. */}
          <div className="grid grid-cols-1 items-center *:col-start-1 *:row-start-1">
            <div
              data-clear
              className={cn(
                "w-fit space-y-5 transition-opacity duration-200",
                moment && "opacity-0"
              )}
            >
              {ending ? (
                <SongPair
                  pair={pair && !moment ? pair : ending}
                  nameOf={(s) => nameSong(s.track_id, s.filename)}
                  spinning={!!playing || !!source}
                  heading={heading}
                />
              ) : named ? (
                <SongHeadline
                  id={named.track_id}
                  song={nameSong(named.track_id, named.filename)}
                  word={FIND[label]}
                  spinning={!!playing || !!source}
                  strikes={fresh}
                  heading={heading}
                  onSleeve={flies ? toSleeve : undefined}
                >
                  {sure}
                </SongHeadline>
              ) : (
                <>
                  {sure}
                  <h1
                    ref={heading}
                    tabIndex={-1}
                    className="display text-5xl outline-none sm:text-6xl lg:text-7xl"
                  >
                    <SoundLines playing={!!playing || !!source}>
                      {isMix
                        ? `${count(songs, "song")} found`
                        : listening
                          ? result
                            ? "Listening for songs"
                            : "Listening"
                          : top
                            ? headline(label)
                            : "No match found"}
                    </SoundLines>
                  </h1>
                </>
              )}
              <p className="max-w-[65ch] text-lg text-muted-foreground">
                {ending ? (
                  <>
                    {mixWords(ending, (s) => nameSong(s.track_id, s.filename).name)} Both are heard
                    from {formatTime(ending.from)} to {formatTime(ending.to)}.
                  </>
                ) : isMix ? (
                  songs === 1 ? (
                    "Part of your clip is a track in your catalogue."
                  ) : (
                    "Your clip holds parts of several tracks in your catalogue, listed in the order you hear them."
                  )
                ) : !result ? (
                  catalogue?.length ? (
                    `Comparing your clip with the ${count(catalogue.length, "song")} in your catalogue.`
                  ) : (
                    "Comparing your clip with your catalogue."
                  )
                ) : listening ? (
                  "The clip as a whole doesn't settle on one track, so it's being checked part by part."
                ) : !top ? (
                  "Nothing in your catalogue resembles this clip. Add the original track to the catalogue, or search global databases."
                ) : label === "high" ? (
                  <>
                    {headline(label)}.
                    {where &&
                      (times.length > 1
                        ? " Your clip is a part that it plays at "
                        : " Your clip starts at ")}
                    {where}
                    {where && (times.length > 1 ? "." : " in the track.")}
                  </>
                ) : label === "medium" ? (
                  <>
                    {headline(label)}.{where && " Your clip fits best at "}
                    {where}
                    {where && "."} Listen to both before you decide.
                  </>
                ) : (
                  <>
                    The closest track is{" "}
                    <Link
                      to={`/catalogue/${top.track_id}`}
                      className="font-semibold break-words text-foreground underline decoration-2 underline-offset-4 hover:decoration-primary"
                    >
                      {nameSong(top.track_id, top.filename).name}
                    </Link>
                    , but there isn&apos;t enough to say it&apos;s the same song.
                    {duration < SET_SECONDS &&
                      ` If this is from a DJ set or a remix, try again with at least ${SET_SECONDS} seconds.`}
                  </>
                )}
              </p>
              {!noVerdict && (!top || result.confidence_label === "low") && (
                <Button variant="outline" className="mt-2" onClick={onSearchGlobal}>
                  <Globe />
                  Search global databases
                </Button>
              )}
            </div>
            {/* The list below announces the same songs. */}
            {find && (
              <div
                key={pair ? "both" : find.track_id}
                data-clear
                className="swap-in relative w-fit max-w-full"
                aria-hidden="true"
              >
                {pair ? (
                  <SongPair
                    pair={pair}
                    nameOf={(s) => nameSong(s.track_id, s.filename)}
                    spinning={!!source}
                  >
                    <p className="max-w-[65ch] text-lg">
                      {mixWords(pair, (s) => nameSong(s.track_id, s.filename).name)}
                    </p>
                  </SongPair>
                ) : (
                  <SongHeadline
                    id={find.track_id}
                    song={nameSong(find.track_id, find.filename)}
                    word={
                      moment?.step === "song" && moment.pair
                        ? MIXED[find.confidence_label]
                        : FIND[find.confidence_label]
                    }
                    spinning={!!source}
                    strikes={fresh}
                    onSleeve={flies ? toSleeve : undefined}
                  >
                    {moment?.step === "notice" && (
                      <p className="swap-in text-xl font-medium">
                        Something else is playing with it
                      </p>
                    )}
                  </SongHeadline>
                )}
              </div>
            )}
          </div>
          <Stage
            hero={hero}
            source={avatar}
            figure={figureFor(trying ? candidate : (shown?.track_id ?? file.name))}
            ground={ground}
            beside={beside}
            agitation={
              pair
                ? moment
                  ? 0.3
                  : 0
                : find
                  ? LEVEL[find.confidence_label].loose * 0.7
                  : listening
                    ? 0.6
                    : isMix
                      ? 0
                      : top
                        ? level.loose
                        : 1
            }
            bpm={bpm}
            resting={!checking && !playing && !source}
            mood={mood}
            cups={[figureFor(left), figureFor(right)]}
            heard={pair ? pair.songs.map((s) => s.track_id).join() : (coloured?.track_id ?? null)}
            noticed={moment?.step === "notice" ? moment.song.track_id : null}
            level={playing || source ? audioLevel : null}
            follow={source && player ? player.beat : null}
            band={!!result && (!noVerdict || (!!ending && !moment))}
            className="mx-auto h-80 w-full max-w-md md:h-112"
          >
            {(sounding || source) && <ListenButton player={player} />}
          </Stage>
        </div>
      </div>

      {/* Clear of the edge where the colour ends. */}
      {(!noVerdict || ending) && <div className="h-8" />}

      <div
        className={cn(
          "grid grid-cols-1 items-start gap-12",
          top && "xl:grid-cols-[minmax(0,1fr)_21rem]"
        )}
      >
        <div className="min-w-0">
          {/* The verdict on a short clip already says that nothing was found. */}
          {(scan.fetchStatus !== "idle" || scan.data || scan.isError) &&
          !(scan.data?.done && !songs && duration < MIX_SECONDS) ? (
            <MixSongs
              scan={scan}
              duration={duration}
              file={file}
              playing={players}
              compareFirst={isMix}
              onRescan={file.size ? onRescan : undefined}
              onArrive={flies ? toList : undefined}
            />
          ) : null}

          {top && whole && !noVerdict && (
            <>
              <ComparePlayer
                file={file}
                part={whole.part}
                placed={!!top.position}
                spans={whole.spans}
                tone={level.tone}
                legend={top.segments.length ? level.legend : undefined}
                playing={players}
                className="rounded-xl bg-card p-4 sm:p-7"
              />
              <dl className="grid gap-x-10 gap-y-6 pt-9 sm:grid-cols-3">
                {reasons(result, top).map(({ title, detail }) => (
                  <div key={title}>
                    <dt className="text-lg font-semibold">{title}</dt>
                    <dd className="mt-1 text-muted-foreground">{detail}</dd>
                  </div>
                ))}
              </dl>
            </>
          )}

          {others.length > 0 && !noVerdict && (
            <section className="mt-12">
              <h2 className="text-xl font-semibold">Next closest tracks</h2>
              <p className="mt-1 max-w-[65ch] text-muted-foreground">
                These came next in a first, rough comparison. That alone doesn&apos;t make them
                matches.
              </p>
              <ul className="mt-2 divide-y divide-border">
                {others.map((match) => {
                  const { name, artist } = nameSong(match.track_id, match.filename)
                  return (
                    <li key={match.track_id} className="flex items-center gap-4 py-2.5">
                      <Print id={match.track_id} className="w-11" />
                      <span className="min-w-0 flex-1">
                        <Link
                          to={`/catalogue/${match.track_id}`}
                          className="block truncate font-medium underline-offset-4 hover:underline"
                        >
                          {name}
                        </Link>
                        {artist && (
                          <span className="block truncate text-sm text-muted-foreground">
                            {artist}
                          </span>
                        )}
                      </span>
                    </li>
                  )
                })}
              </ul>
            </section>
          )}
        </div>
        {result && <MatchSlip slip={slip} text={words} fresh={fresh} />}
      </div>
    </div>
  )
}
