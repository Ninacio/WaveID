import { plain, type ListedSong } from "./read-songs.ts"

/** Scores what was named in a DJ set against the songs that were really played. */

/** A song that WaveID or a service named, and where. */
export interface NamedSong {
  key: string
  title: string
  artist: string
  spans: [start: number, end: number][]
}

/** What a name turned out to be: the key of the song it stands for, or one of these. */
export const WRONG = "wrong"
export const UNSURE = "unsure"
export type Links = Record<string, string>

export interface Judged {
  named: NamedSong
  /** Null if it is wrong, or can't be judged. */
  song: ListedSong | null
  unsure: boolean
  /** Why someone should look at it. */
  note: "version" | "no-artist" | "elsewhere" | null
  /** The song it would have been, had it been named at the right time. */
  elsewhere: ListedSong | null
  byHand: boolean
}

/** Tracklists are often written by ear, and songs are blended in over a minute or so. */
const LEEWAY = 90
/** How long a song may last after the last time in the list. */
const LAST = 600

const ASIDE = /[([{][^()[\]{}]*[)\]}]/g
const GUEST = /\s(?:feat|ft|featuring)\b\.?\s.*$/i
const ALTERED =
  /\b(?:remix|mix|edit|bootleg|version|live|flip|rework|refix|vip|mashup|instrumental|acoustic|sped|slowed|dub|cover)\b/i
const SAME_RECORDING = /\b(?:original|extended|radio|album|single|official|explicit|clean)\b/i

function mainTitle(title: string) {
  const bare = title
    .replace(ASIDE, " ")
    .replace(GUEST, "")
    .split(/\s+[-\u2010-\u2015]\s+/)[0]
  return plain(bare) || plain(title)
}

/** The same title in another language is often put in brackets. */
const inBrackets = (title: string) => (title.match(ASIDE) ?? []).map(plain).filter(Boolean)

function sameTitle(a: string, b: string) {
  const [one, two] = [mainTitle(a), mainTitle(b)]
  return nearly(one, two) || inBrackets(a).includes(two) || inBrackets(b).includes(one)
}

/** What makes it another version, such as "sefa remix". */
function versionOf(title: string) {
  const [, ...after] = title.replace(ASIDE, " ").split(/\s+[-\u2010-\u2015]\s+/)
  return [...(title.match(ASIDE) ?? []), ...after]
    .filter((part) => ALTERED.test(part) && !SAME_RECORDING.test(part))
    .map(plain)
    .sort()
    .join()
}

function people({ artist, title }: { artist: string; title: string }) {
  const guests = GUEST.exec(title.replace(/[()[\]{}]/g, " "))?.[0].replace(/^\s\S+\s/, "") ?? ""
  const all = [artist, guests].filter(Boolean)
  const each = all.flatMap((names) =>
    names.split(/\s*(?:[,;/&+]|\s(?:x|vs\.?|and|feat\.?|ft\.?|featuring|with)\s)\s*/i)
  )
  return [...new Set([...all, ...each].map((name) => plain(name.replace(/^the\s/i, ""))))].filter(
    Boolean
  )
}

/** How many letters have to change to turn one into the other. */
function distance(a: string, b: string) {
  let row = Array.from({ length: b.length + 1 }, (_, i) => i)
  for (let i = 1; i <= a.length; i++) {
    const next = [i]
    for (let j = 1; j <= b.length; j++) {
      next.push(Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + Number(a[i - 1] !== b[j - 1])))
    }
    row = next
  }
  return row[b.length]
}

const digits = (text: string) => text.replace(/\P{N}/gu, "")

/** The same, but for a slip in the spelling. A different number is a different song. */
function nearly(a: string, b: string) {
  if (a === b) return true
  const [short, long] = [a.length, b.length].sort((x, y) => x - y)
  const slips = Math.floor(long / 7)
  return short > 4 && long - short <= slips && digits(a) === digits(b) && distance(a, b) <= slips
}

interface Name {
  title: string
  artist: string
}

/** A file without tags is often called "Artist - Title". */
function split(name: Name): Name {
  const cut = !name.artist && /^(.+?)\s+[-\u2010-\u2015]\s+(.+)$/.exec(name.title)
  return cut ? { artist: cut[1], title: cut[2] } : name
}

const shared = (a: string[], b: string[]) => a.some((x) => b.some((y) => nearly(x, y)))

/** Whether two names mean the same song, and if so, what is still in doubt. */
export function sameSong(one: Name, two: Name): { note: Judged["note"] } | null {
  const [a, b] = [split(one), split(two)]
  const doubt = { note: versionOf(a.title) === versionOf(b.title) ? null : ("version" as const) }
  if (a.artist && b.artist) {
    if (sameTitle(a.title, b.title) && shared(people(a), people(b))) return doubt
    // Written the other way round, "Title - Artist".
    const turned = { artist: b.title.replace(ASIDE, " "), title: b.artist }
    const isTurned = sameTitle(a.title, turned.title) && shared(people(a), people(turned))
    return isTurned ? doubt : null
  }
  if (mainTitle(a.title) === mainTitle(b.title)) {
    return { note: a.artist || b.artist ? "no-artist" : doubt.note }
  }
  // One is a single line, such as "1 Thing by Amerie", that holds both names of the other.
  const [line, full] = a.artist ? [b, a] : [a, b]
  if (!full.artist) return null
  const whole = plain(line.title)
  const holds =
    whole.includes(mainTitle(full.title)) &&
    people(full).some((p) => p.length > 1 && whole.includes(p))
  return holds ? doubt : null
}

/** Where a listed song plays, up to the next one. Empty if the list has no time for it. */
function stretches(song: ListedSong, all: number[]): [number, number][] {
  return song.times.map((time) => [time, all.find((t) => t > time) ?? time + LAST])
}

/** Finds the song each name stands for. `links` are the choices made by hand. */
export function judge(songs: ListedSong[], names: NamedSong[], links: Links): Judged[] {
  const all = [...new Set(songs.flatMap((song) => song.times))].sort((a, b) => a - b)
  const places = new Map(songs.map((song) => [song, stretches(song, all)]))
  const isAt = (song: ListedSong, { spans }: NamedSong) => {
    const heard = places.get(song) ?? []
    if (!heard.length || !spans.length) return true
    return heard.some(([from, to]) =>
      spans.some(([start, end]) => start < to + LEEWAY && end > from - LEEWAY)
    )
  }
  return names.map((named) => {
    const nothing = { named, song: null, unsure: false, note: null, elsewhere: null, byHand: false }
    const choice = links[named.key]
    if (choice === WRONG) return { ...nothing, byHand: true }
    if (choice === UNSURE) return { ...nothing, unsure: true, byHand: true }
    const chosen = songs.find((song) => song.key === choice && !song.unnamed)
    if (chosen) return { ...nothing, song: chosen, byHand: true }

    const alike = songs.flatMap((song) => {
      const same = song.unnamed ? null : sameSong(song, named)
      return same ? [{ song, note: same.note, here: isAt(song, named) }] : []
    })
    const best = alike.sort(
      (a, b) => Number(b.here) - Number(a.here) || Number(!!a.note) - Number(!!b.note)
    )[0]
    if (best?.here) return { ...nothing, song: best.song, note: best.note }
    if (best) return { ...nothing, note: "elsewhere" as const, elsewhere: best.song }
    // Where the list itself has no name, there is nothing to hold it against. Without leeway,
    // or wrong names nearby would be let off too.
    const blanks = songs.filter((s) => s.unnamed).flatMap((s) => places.get(s) ?? [])
    const inBlank = ([start, end]: [number, number]) =>
      blanks.some(([from, to]) => (start + end) / 2 >= from && (start + end) / 2 < to)
    return { ...nothing, unsure: named.spans.length > 0 && named.spans.every(inBlank) }
  })
}

export interface SongRow {
  song: ListedSong
  waveid: boolean
  /** Null while the service's results aren't there. */
  service: boolean | null
}

export interface Tally {
  songs: number
  found: number
  wrong: number
  /** The rest is null while the service's results aren't there. */
  service: { found: number; wrong: number; gaps: number; filled: number } | null
}

export function rowsFor(
  songs: ListedSong[],
  waveid: Judged[],
  service: Judged[] | null
): SongRow[] {
  const by = (judged: Judged[]) => new Set(judged.map((j) => j.song?.key))
  const [ours, theirs] = [by(waveid), service && by(service)]
  return songs
    .filter((song) => !song.unnamed)
    .map((song) => ({
      song,
      waveid: ours.has(song.key),
      service: theirs && theirs.has(song.key),
    }))
}

const wrongIn = (judged: Judged[]) => judged.filter((j) => !j.song && !j.unsure).length

export function tally(rows: SongRow[], waveid: Judged[], service: Judged[] | null): Tally {
  const gaps = rows.filter((row) => row.service === false)
  return {
    songs: rows.length,
    found: rows.filter((row) => row.waveid).length,
    wrong: wrongIn(waveid),
    service: service && {
      found: rows.length - gaps.length,
      wrong: wrongIn(service),
      gaps: gaps.length,
      filled: gaps.filter((row) => row.waveid).length,
    },
  }
}

/** Over several sets. The service's side only counts the sets that have its results. */
export function sum(tallies: Tally[]): Tally {
  const total = (values: number[]) => values.reduce((all, value) => all + value, 0)
  const both = tallies.flatMap((t) => (t.service ? [t.service] : []))
  return {
    songs: total(tallies.map((t) => t.songs)),
    found: total(tallies.map((t) => t.found)),
    wrong: total(tallies.map((t) => t.wrong)),
    service: both.length
      ? {
          found: total(both.map((t) => t.found)),
          wrong: total(both.map((t) => t.wrong)),
          gaps: total(both.map((t) => t.gaps)),
          filled: total(both.map((t) => t.filled)),
        }
      : null,
  }
}
