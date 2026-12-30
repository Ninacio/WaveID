import { COBALT, drawPrint, figureFor, groundFor } from "@/lib/chladni"
import { formatDuration } from "@/lib/format"
import { Listener } from "@/lib/listener"
import { BAND, BAND_WIDTH, CUPS, GAP, HEAD, NECK_AT, SHOULDERS, TILT } from "@/lib/mark"
import type { Level, Slip } from "@/lib/slip"

/** Prints a match slip as a picture, so that what is on the page is what gets sent. */

const WIDTH = 360
const EDGE = 26
const INNER = WIDTH - 2 * EDGE
/** The torn ends. */
const TOOTH = 8
const TEAR = 5
/** Colour around the slip in the picture that is sent. */
const MAT = 36

const PAPER = "#ffffff"
const INK = "#15143a"
const FAINT = "#5a5c80"
const LINE = "#c9cde4"
const PLAIN = "#dfe4f7"
const BRASS = "#ffc629"

const TEXT = '"Instrument Sans Variable", system-ui, sans-serif'
const DISPLAY = '"Anybody Variable", "Instrument Sans Variable", system-ui, sans-serif'

const LEVELS: Record<Level, [bars: number, label: string]> = {
  high: [3, "High confidence"],
  medium: [2, "Medium confidence"],
  low: [1, "Low confidence"],
}

/** The most pixels a phone will hold in one canvas, with room to spare. */
const MOST_PIXELS = 12e6
const TALLEST = 12000

const surface = (width: number, height: number) => {
  const canvas = document.createElement("canvas")
  canvas.width = Math.round(width)
  canvas.height = Math.round(height)
  return canvas
}

const pen = (canvas: HTMLCanvasElement) => {
  const context = canvas.getContext("2d")
  if (!context) throw new Error("This browser can't draw the slip.")
  return context
}

/** Lays a slip out from top to bottom. Nothing is drawn until its height is known. */
class Sheet {
  y = 0
  private steps: ((on: CanvasRenderingContext2D) => void)[] = []
  private ruler = pen(surface(1, 1))

  add(step: (on: CanvasRenderingContext2D) => void) {
    this.steps.push(step)
  }

  private style(on: CanvasRenderingContext2D, font: string) {
    on.font = font
    on.fontStretch = font.includes("Anybody") ? "semi-expanded" : "normal"
  }

  measure(text: string, font: string) {
    this.style(this.ruler, font)
    return this.ruler.measureText(text).width
  }

  /** `text` in lines no wider than `width`; what doesn't fit in `most` lines is cut off. */
  wrap(text: string, font: string, width: number, most = 6): string[] {
    const fits = (line: string) => this.measure(line, font) <= width
    const lines: string[] = []
    let line = ""
    for (const word of text.split(/\s+/)) {
      if (fits(line ? `${line} ${word}` : word)) {
        line = line ? `${line} ${word}` : word
        continue
      }
      if (line) lines.push(line)
      line = ""
      // A word too long for a line of its own is broken anywhere.
      for (const letter of word) {
        if (line && !fits(line + letter)) {
          lines.push(line)
          line = ""
        }
        line += letter
      }
    }
    if (line) lines.push(line)
    if (lines.length <= most) return lines
    let last = lines[most - 1]
    while (last && !fits(`${last}…`)) last = [...last].slice(0, -1).join("")
    return [...lines.slice(0, most - 1), `${last.trimEnd()}…`]
  }

  /** `y` is the baseline. */
  print(text: string, x: number, y: number, font: string, color = INK, right = false) {
    this.add((on) => {
      this.style(on, font)
      on.fillStyle = color
      on.textAlign = right ? "right" : "left"
      on.fillText(text, x, y)
    })
  }

  /** Several lines from here down. */
  block(lines: string[], font: string, height: number, color = INK, x = EDGE) {
    for (const line of lines) {
      this.y += height
      this.print(line, x, this.y - height * 0.24, font, color)
    }
  }

  /** The dashes along which a slip is folded. */
  fold() {
    const y = this.y + 18
    this.add((on) => {
      on.strokeStyle = LINE
      on.lineWidth = 1.5
      on.setLineDash([5, 5])
      on.beginPath()
      on.moveTo(EDGE, y)
      on.lineTo(WIDTH - EDGE, y)
      on.stroke()
      on.setLineDash([])
    })
    this.y += 36
  }

  /** `x` is the right edge. */
  bars(filled: number, x: number, y: number) {
    this.add((on) => {
      for (let bar = 0; bar < 3; bar++) {
        on.fillStyle = bar < filled ? INK : LINE
        on.beginPath()
        on.roundRect(x - (3 - bar) * 17 + 3, y, 14, 6, 3)
        on.fill()
      }
    })
  }

  draw(scale: number) {
    const canvas = surface(WIDTH * scale, this.y * scale)
    const on = pen(canvas)
    on.scale(scale, scale)
    on.beginPath()
    on.moveTo(0, TEAR)
    for (let x = 0; x < WIDTH; x += TOOTH) {
      on.lineTo(x + TOOTH / 2, 0)
      on.lineTo(x + TOOTH, TEAR)
    }
    for (let x = WIDTH; x > 0; x -= TOOTH) {
      on.lineTo(x, this.y - TEAR)
      on.lineTo(x - TOOTH / 2, this.y)
    }
    on.lineTo(0, this.y - TEAR)
    on.closePath()
    on.fillStyle = PAPER
    on.fill()
    for (const step of this.steps) step(on)
    return canvas
  }
}

/** The avatar with a cup slipped off, as dots within a box of this size. */
function unmoved(filename: string, width: number, height: number) {
  const canvas = surface(width, height)
  const avatar = new Listener(canvas, 9000, true)
  avatar.driven = true
  avatar.mood = "nothing"
  avatar.resting = true
  avatar.showOnCups(figureFor(filename))
  avatar.finish()
  const { x, y, shown } = avatar.advance(0)
  return Array.from(x, (share, i) => [share * width, y[i] * height]).filter((_, i) => shown?.[i])
}

/** The song's figure on its own colour; for no song, the avatar in sand that never settled. */
function plate(sheet: Sheet, id: string | null, filename: string) {
  const { y } = sheet
  const height = 138
  const print = surface(1, 1)
  const ground = id ? groundFor(id) : null
  if (id && ground) drawPrint(print, figureFor(id), ground.sand, 360, INNER / height)
  sheet.add((on) => {
    on.fillStyle = ground?.plate ?? PLAIN
    on.beginPath()
    on.roundRect(EDGE, y, INNER, height, 4)
    on.fill()
    if (ground) {
      on.drawImage(print, EDGE, y, INNER, height)
      return
    }
    on.fillStyle = INK
    const scatter = (i: number) => {
      const x = Math.sin(i * 127.1) * 43758.5453
      return x - Math.floor(x)
    }
    for (let i = 0; i < 700; i++) {
      const across = 6 + scatter(i) * (INNER - 14)
      // Clear of the avatar.
      if (Math.abs(across - INNER / 2) < height * 0.42) continue
      on.globalAlpha = 0.35 + 0.5 * scatter(i + 0.7)
      on.fillRect(EDGE + across, y + 6 + scatter(i + 0.3) * (height - 14), 1.6, 1.6)
    }
    on.globalAlpha = 1
    for (const [left, top] of unmoved(filename, INNER, height)) {
      on.fillRect(EDGE + left, y + top, 0.9, 0.9)
    }
  })
  sheet.y += height
}

function lay(slip: Slip): Sheet {
  const sheet = new Sheet()

  sheet.add((on) => {
    on.fillStyle = BRASS
    on.beginPath()
    on.roundRect(EDGE, 26, 26, 26, 3)
    on.fill()
    on.save()
    on.translate(EDGE, 26)
    on.scale(26 / 32, 26 / 32)
    on.beginPath()
    on.roundRect(0, 0, 32, 32, 3.7)
    on.clip()
    // A little smaller than the plate, and standing on its edge.
    on.translate(16, 32)
    on.scale(0.88, 0.88)
    on.translate(-16, -32)
    on.fillStyle = INK
    on.fill(new Path2D(SHOULDERS))
    on.translate(...NECK_AT)
    on.rotate((TILT * Math.PI) / 180)
    on.translate(-NECK_AT[0], -NECK_AT[1])
    on.fill(new Path2D(HEAD))
    const [cups, band] = [new Path2D(CUPS), new Path2D(BAND)]
    on.strokeStyle = BRASS
    on.lineWidth = 2 * GAP
    on.stroke(cups)
    on.lineWidth = BAND_WIDTH + 2 * GAP
    on.stroke(band)
    on.fillStyle = on.strokeStyle = COBALT.plate
    on.lineWidth = BAND_WIDTH
    on.stroke(band)
    on.fill(cups, "evenodd")
    on.restore()
  })
  sheet.print("WaveID", EDGE + 35, 45, `800 17px ${DISPLAY}`)
  if (slip.when) {
    const date = new Date(slip.when).toLocaleString("en-GB", {
      day: "numeric",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    })
    sheet.print(date, WIDTH - EDGE, 44, `500 13px ${TEXT}`, FAINT, true)
  }
  sheet.y = 70

  const { song, level } = slip
  if (!slip.songs.length) {
    plate(sheet, song?.id ?? null, slip.filename)
    sheet.y += 14
  }

  if (song) {
    sheet.block([slip.verdict], `500 15px ${TEXT}`, 22)
    sheet.y += 4
    const size = [38, 32, 27, 23].find((px, i, all) => {
      const font = `800 ${px}px ${DISPLAY}`
      const longest = Math.max(...song.name.split(/\s+/).map((w) => sheet.measure(w, font)))
      const few = sheet.wrap(song.name, font, INNER).length <= (i ? 3 : 2)
      return i === all.length - 1 || (longest <= INNER && few)
    })!
    const font = `800 ${size}px ${DISPLAY}`
    sheet.block(sheet.wrap(song.name, font, INNER, 4), font, size * 1.04)
    if (song.artist) {
      sheet.y += 6
      const artist = `600 17px ${TEXT}`
      sheet.block(sheet.wrap(song.artist, artist, INNER, 2), artist, 23)
    }
  } else {
    const font = `800 30px ${DISPLAY}`
    sheet.block(sheet.wrap(slip.verdict, font, INNER), font, 32)
  }
  if (level) {
    const [filled, label] = LEVELS[level]
    sheet.y += 10
    sheet.bars(filled, EDGE + 48, sheet.y + 6)
    sheet.print(label, EDGE + 58, sheet.y + 14, `600 14px ${TEXT}`)
    sheet.y += 18
  }

  if (slip.rows.length) {
    sheet.fold()
    const name = `500 14px ${TEXT}`
    const bold = `600 14px ${TEXT}`
    for (const [label, value] of slip.rows) {
      sheet.print(label, EDGE, sheet.y + 14, name, FAINT)
      const room = INNER - sheet.measure(label, name) - 18
      for (const line of sheet.wrap(value, bold, room, 4)) {
        sheet.print(line, WIDTH - EDGE, sheet.y + 14, bold, INK, true)
        sheet.y += 19
      }
      sheet.y += 6
    }
    sheet.y -= 9
  }

  if (slip.songs.length) {
    sheet.fold()
    const name = `600 15px ${TEXT}`
    const small = `500 13px ${TEXT}`
    const x = EDGE + 52
    for (const found of slip.songs) {
      const { y } = sheet
      const ground = groundFor(found.id)
      const print = surface(1, 1)
      drawPrint(print, figureFor(found.id), ground.sand, 120)
      sheet.add((on) => {
        on.fillStyle = ground.plate
        on.fillRect(EDGE, y + 1, 40, 40)
        on.drawImage(print, EDGE + 3, y + 4, 34, 34)
      })
      const [filled] = LEVELS[found.level]
      sheet.bars(filled, WIDTH - EDGE, y + 6)
      sheet.block(sheet.wrap(found.name, name, INNER - 52 - 60, 2), name, 19, INK, x)
      if (found.artist) {
        sheet.block(sheet.wrap(found.artist, small, INNER - 52, 1), small, 17, INK, x)
      }
      const details = [found.times, found.share, found.from, found.changes].filter(Boolean)
      sheet.block(details, small, 17, FAINT, x)
      sheet.y = Math.max(sheet.y, y + 42) + 14
    }
    sheet.y -= 18
  }

  sheet.fold()
  const { outline } = slip
  const [marks = [], ...under] = slip.marks
  if (outline?.length) {
    const top = sheet.y
    const tall = 46
    const step = INNER / outline.length
    // Of a song under another one.
    const low = 14
    const lineAt = (line: number) => top + tall + 7 + line * (low + 3)
    sheet.add((on) => {
      // The colours of the songs, as on the timeline.
      const colour = ({ from, to, id }: (typeof marks)[number], y: number, height: number) => {
        on.fillStyle = groundFor(id).plate
        on.fillRect(EDGE + from * INNER, y, Math.max(1, (to - from) * INNER - 1), height)
      }
      for (const mark of marks) colour(mark, top - 4, tall + 8)
      under.forEach((row, line) => row.forEach((mark) => colour(mark, lineAt(line), low)))
      outline.forEach((loud, i) => {
        const at = (i + 0.5) / outline.length
        const mark = marks.find(({ from, to }) => at >= from && at < to)
        on.fillStyle = mark ? groundFor(mark.id).sand : marks.length ? FAINT : INK
        const height = Math.max(2, loud ** 1.3 * tall)
        on.fillRect(EDGE + i * step, top + (tall - height) / 2, step * 0.62, height)
      })
    })
    sheet.y += tall + 12 + under.length * (low + 3)
  }
  const small = `500 13px ${TEXT}`
  const length = formatDuration(slip.duration)
  const room = INNER - sheet.measure(length, small) - 14
  const [first, ...rest] = sheet.wrap(slip.filename, small, room, 2)
  sheet.print(length, WIDTH - EDGE, sheet.y + 13, small, INK, true)
  sheet.block([first, ...rest], small, 17)
  sheet.y += 12
  for (const note of slip.notes) {
    const font = `600 13px ${TEXT}`
    sheet.block(sheet.wrap(note, font, INNER), font, 18)
    sheet.y += 4
  }
  const footer = "Found by comparing the sound itself. This slip doesn't say who owns a song."
  sheet.block(sheet.wrap(footer, `500 12px ${TEXT}`, INNER), `500 12px ${TEXT}`, 16, FAINT)
  sheet.y += 24
  return sheet
}

const toBlob = (canvas: HTMLCanvasElement) =>
  new Promise<Blob>((resolve, reject) =>
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error("This browser can't draw the slip."))),
      "image/png"
    )
  )

const toAddress = (blob: Blob) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result as string)
    reader.onerror = () => reject(new Error("This browser can't show the slip."))
    reader.readAsDataURL(blob)
  })

export interface Printed {
  /** The slip alone, as an address: the server's rules let pages show no other kind. */
  paper: string
  /** The slip on its song's colour, to keep or send. Drawn when first asked for: it is slow
   * enough to hold up whatever moves on the page. */
  card: () => Promise<Blob>
  width: number
  height: number
}

export async function drawSlip(slip: Slip): Promise<Printed> {
  const words = JSON.stringify(slip)
  await Promise.all([
    document.fonts.load(`800 30px ${DISPLAY}`, `WaveID ${words}`),
    document.fonts.load(`500 14px ${TEXT}`, words),
  ])
  const sheet = lay(slip)
  const wide = WIDTH + 2 * MAT
  const tall = sheet.y + 2 * MAT
  const scale = Math.min(3, Math.sqrt(MOST_PIXELS / (wide * tall)), TALLEST / tall)
  const paper = sheet.draw(scale)
  const drawCard = () => {
    const card = surface(wide * scale, tall * scale)
    const on = pen(card)
    on.fillStyle = slip.song ? groundFor(slip.song.id).plate : slip.songs.length ? BRASS : PLAIN
    on.fillRect(0, 0, card.width, card.height)
    on.shadowColor = "rgb(21 20 58 / 0.28)"
    on.shadowBlur = 22 * scale
    on.shadowOffsetY = 8 * scale
    on.drawImage(paper, MAT * scale, MAT * scale)
    return toBlob(card)
  }
  let card: Promise<Blob> | null = null
  return {
    paper: await toAddress(await toBlob(paper)),
    card: () => (card ??= drawCard()),
    width: WIDTH,
    height: sheet.y,
  }
}
