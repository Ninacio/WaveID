/** Reads the songs out of a pasted tracklist, or out of what a recognition service sent back. */

export interface ListedSong {
  /** Stays the same when the list is read again, however the name is written. */
  key: string
  /** As it was written, without its number and time. */
  label: string
  title: string
  /** Empty if the line doesn't say which part is the artist. */
  artist: string
  /** When it starts, in seconds. Empty if the list has no times. */
  times: number[]
  /** A place the list itself can't name, such as "ID - ID". */
  unnamed: boolean
}

export interface ReadList {
  songs: ListedSong[]
  /** Lines that don't look like songs. */
  skipped: string[]
}

const DASH = /\s+[-\u2010-\u2015]\s+/
const CLOCK = String.raw`(?:(\d{1,2}):)?(\d{1,3}):(\d{2})(?:\.\d+)?`
const LEADING = new RegExp(
  String.raw`^[[(]?${CLOCK}[\])]?(?:\s*[-\u2010-\u2015]\s*[[(]?${CLOCK}[\])]?)?(?=\s|$|[-|.)])[\s|.)\u2010-\u2015-]*`
)
const TRAILING = new RegExp(String.raw`[\s|\u2010-\u2015-]+[[(]?${CLOCK}[\])]?$`)
const NUMBERED =
  /^(?:#?\d{1,3}\s*[.)\]:](?!\d)\s*|#\d{1,3}\s+|\d{1,3}\t+|0\d\s*[-\u2010-\u2015]\s+)/
const ALONGSIDE = /^(?:w\/|\+)\s*/i
/** Under a tracklist that was exported here, each song's share of the clip. */
const SHARES = /^share of the clip:\s*$/im
const NAMELESS = /^(?:id|unknown|unknown track|unreleased id|\?+)$/i

const seconds = (match: RegExpMatchArray) =>
  Number(match[1] ?? 0) * 3600 + Number(match[2]) * 60 + Number(match[3])

/** Letters and digits only, so that accents, capitals and signs don't matter. */
export const plain = (text: string) =>
  text
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/&/g, "and")
    .replace(/[^\p{L}\p{N}]/gu, "")

export function songOf(title: string, artist: string, times: number[]): ListedSong {
  const label = [artist, title].filter(Boolean).join(" - ")
  const unnamed = NAMELESS.test(title.trim())
  return { key: `${plain(artist)}|${plain(title)}`, label, title, artist, times, unnamed }
}

/** The same song twice is one song with two times. Places without a name stay apart. */
function gather(songs: ListedSong[]): ListedSong[] {
  const known = new Map<string, ListedSong>()
  for (const song of songs) {
    const key = song.unnamed ? `${song.key}|${song.times[0] ?? known.size}` : song.key
    const before = known.get(key)
    if (!before) known.set(key, { ...song, key })
    else before.times = [...new Set([...before.times, ...song.times])].sort((a, b) => a - b)
  }
  return [...known.values()]
}

function nameIn(line: string, times: number[]) {
  const cut = DASH.exec(line)
  return cut
    ? songOf(line.slice(cut.index + cut[0].length).trim(), line.slice(0, cut.index).trim(), times)
    : songOf(line, "", times)
}

export function readTracklist(text: string): ReadList {
  const lines = text
    .split(SHARES)[0]
    .split(/\r?\n/)
    .map((line) => line.replace(/^\ufeff/, "").trim())
    .filter(Boolean)
    .map((line) => {
      let rest = line.replace(NUMBERED, "")
      const lead = LEADING.exec(rest)
      if (lead) rest = rest.slice(lead[0].length).replace(NUMBERED, "")
      return { line, rest: rest.trim(), at: lead ? seconds(lead) : null }
    })
  // Some lists put the time last, where a single one may just as well be part of a name.
  const ends = lines.map(({ rest, at }) => (at === null ? TRAILING.exec(rest) : null))
  if (!lines.some(({ at }) => at !== null) && ends.filter(Boolean).length * 2 > lines.length) {
    lines.forEach((entry, i) => {
      const end = ends[i]
      if (!end) return
      entry.at = seconds(end)
      entry.rest = entry.rest.slice(0, end.index).trim()
    })
  }

  // A few titles and links around the list don't change what kind it is.
  const enough = (some: number) => some * 3 >= lines.length
  const timed = enough(lines.filter(({ at }) => at !== null).length)
  const dashed = enough(lines.filter(({ rest }) => DASH.test(rest)).length)
  const songs: ListedSong[] = []
  const skipped: string[] = []
  let last: number | null = null
  for (const { line, rest, at } of lines) {
    const beside = ALONGSIDE.test(rest)
    const name = rest.replace(ALONGSIDE, "").trim()
    const isSong =
      plain(name) || NAMELESS.test(name)
        ? at !== null || beside || DASH.test(name) || (!timed && !dashed && !/:$/.test(name))
        : false
    if (!isSong || /^https?:\/\//i.test(name)) {
      skipped.push(line)
      continue
    }
    // What is mixed in has the time of the song it is mixed into.
    const time: number | null = at ?? (beside ? last : null)
    last = time
    songs.push(nameIn(name, time === null ? [] : [time]))
  }
  return { songs: gather(songs), skipped }
}

type Json = null | string | number | boolean | Json[] | { [name: string]: Json }

function timeOf(value: Json | undefined): number | null {
  if (typeof value === "number") return value
  const match = typeof value === "string" && new RegExp(`^${CLOCK}$`).exec(value.trim())
  return match ? seconds(match) : null
}

/** Every object with a title and an artist, wherever it is. */
function songsIn(value: Json, at: number | null): ListedSong[] {
  if (Array.isArray(value)) return value.flatMap((item) => songsIn(item, at))
  if (value === null || typeof value !== "object") return []
  const here = timeOf(value.offset) ?? at
  const { title, artist, artists } = value
  const names = Array.isArray(artists)
    ? artists.map((one) => (one && typeof one === "object" && !Array.isArray(one) ? one.name : one))
    : [artist]
  if (typeof title === "string" && typeof names[0] === "string") {
    // Milliseconds into the piece that was listened to. Its "timecode" is a place in the song.
    const into = typeof value.start_offset === "number" ? value.start_offset / 1000 : 0
    return [songOf(title, names.join(", "), here === null ? [] : [here + into])]
  }
  return Object.values(value).flatMap((item) => songsIn(item, here))
}

function rowsOf(csv: string, mark: string): string[][] {
  const rows: string[][] = [[]]
  let cell = ""
  let quoted = false
  for (let i = 0; i <= csv.length; i++) {
    const c = csv[i]
    if (quoted && c !== undefined) {
      if (c !== '"') cell += c
      else if (csv[i + 1] === '"') cell += csv[++i]
      else quoted = false
    } else if (c === '"' && !cell) quoted = true
    else if (c === mark || c === "\n" || c === undefined) {
      rows.at(-1)!.push(cell.trim())
      cell = ""
      if (c === "\n") rows.push([])
    } else cell += c
  }
  return rows
}

function readSheet(text: string): ReadList | null {
  const top = text.slice(0, text.indexOf("\n")).toLowerCase()
  const mark = [",", ";", "\t"].find((c) => top.split(c).length > 2)
  if (!mark) return null
  const [head, ...rows] = rowsOf(text, mark)
  const column = (...names: string[]) =>
    head.findIndex((cell) => names.includes(cell.toLowerCase().replace(/^\ufeff/, "")))
  const [title, artist, at] = [
    column("title", "song", "track"),
    column("artist", "artists"),
    column("offset", "start", "start time", "time"),
  ]
  if (title < 0 || artist < 0) return null
  const songs = rows
    .filter((row) => row[title])
    .map((row) => {
      const time = at < 0 ? null : timeOf(row[at])
      return songOf(row[title], row[artist] ?? "", time === null ? [] : [time])
    })
  return { songs: gather(songs), skipped: [] }
}

/** What a service named: its raw reply, a spreadsheet, or a list written like a tracklist.
 * Places where it named nothing are left out. */
export function readResults(text: string): ReadList {
  const named = ({ songs, skipped }: ReadList) => ({
    songs: songs.filter((song) => !song.unnamed),
    skipped,
  })
  if (/^\s*[[{]/.test(text)) {
    try {
      return named({ songs: gather(songsIn(JSON.parse(text) as Json, null)), skipped: [] })
    } catch {
      // A list may begin with a bracket too, as in "[0:00] Artist - Title".
    }
  }
  return named(readSheet(text.trim()) ?? readTracklist(text))
}
