import { Backdrop, Cover, type Clearing } from "@/lib/backdrop"
import type { Figure, Ground } from "@/lib/chladni"
import { FOOT, Listener, plateSide, UNIT } from "@/lib/listener"
import { sandStrength } from "@/lib/preferences"

/** One layer of sand for a whole page. It stays in the window while the page scrolls over it,
 * and the same grains form the avatar, then whatever each section wants to show. */

/** Draws what the grains should form: white where they lie, red for the second ink. The
 * more see-through, the thinner. Everything is in pixels of the element it is shown in. */
export type Drawing = (context: CanvasRenderingContext2D, width: number, height: number) => void

export interface Inks {
  /** The colour of the page. */
  ground: Ground
  shape: string
  accent: string
  loose: string
}

export interface Station {
  /** Where the shape appears. */
  place: HTMLElement
  /** What has to be on screen for it to form. */
  when: HTMLElement
  /** Null for the avatar. */
  draw: Drawing | null
  inks: Inks
  /** What the loose sand around it settles into. */
  figure: Figure
  /** How much loose sand there is around it, 0 to 1. */
  density: number
  /** How restless the loose sand is, 0 to 1. */
  agitation: number
  /** 0: the shape is clear. 1: its grains don't hold together. */
  blur: number
}

interface Entry extends Station {
  x: Float32Array
  y: Float32Array
  second: Uint8Array
  width: number
  height: number
  stale: boolean
  /** Counts the times its shape has changed. */
  version: number
}

/** The part of the window, from the top, at which a section takes over. */
const LINE = 0.62
/** The least scrolling a change of shape takes, as a share of the window. */
const LEAST = 0.3
/** Pixels of the page to a point in which shapes are worked out. */
const COARSE = 2
/** The most pixels to draw in a frame. */
const MOST_PIXELS = 2_400_000
/** Seconds it keeps moving once nothing disturbs it. */
const REST_AFTER = 4
/** Pixels around the pointer that are swept. */
const REACH = 64
/** How long a colour takes to run over the page, in milliseconds. */
const SPREAD_MS = 2000
/** How long a section has to be read before its colour comes, in seconds. On the way past it
 * the page keeps the colour it has. */
const STAY = 0.25

/** A colour running over the page from a point in the window. */
interface Front {
  inks: Inks
  x: number
  y: number
  /** How far it has to go, in pixels, and how far it has got. */
  far: number
  radius: number
  age: number
  /** Null when only the colour of the sand changes. */
  layer: HTMLElement | null
}

type Colour = [number, number, number]

function channels(hex: string): Colour {
  const n = parseInt(hex.slice(1), 16)
  return [n >> 16, (n >> 8) & 255, n & 255]
}

const packed = ([r, g, b]: Colour, alpha = 255) =>
  ((alpha << 24) | (Math.round(b) << 16) | (Math.round(g) << 8) | Math.round(r)) >>> 0

export class PageSand {
  /** Told when the page changes colour, with the milliseconds it takes to reach a point of
   * the window. */
  onGround: ((ground: Ground, reach: (x: number, y: number) => number) => void) | null = null
  /** How loud the page is, 0 to 1. */
  level: (() => number) | null = null
  /** The avatar's share of the sound, for the loose sand around it. */
  avatarLevel: (() => number) | null = null

  readonly avatar: Listener
  private loose: Backdrop
  private still: boolean
  private count: number
  private entries: Entry[] = []
  private canvas: HTMLCanvasElement | null = null
  private context: CanvasRenderingContext2D | null = null
  private image: ImageData | null = null
  private pixels = new Uint32Array(0)
  private width = 0
  private height = 0
  private scale = 1

  private x: Float32Array
  private y: Float32Array
  private chance: Float32Array
  /** How far the page must have got before each grain leaves for the next shape. */
  private turn: Float32Array
  /** The shape each grain belongs to, and that shape's version. */
  private home: (Entry | null)[]
  private seen: Int32Array
  private locked: Uint8Array
  /** How fast each grain is going, 0 to 1. */
  private gait: Float32Array

  private current: Entry | null = null
  /** Seconds since the current section was reached. */
  private stay = 0
  /** What each part of the window is coloured by: the last one that has reached it. */
  private fronts: Front[] = []
  private floor: HTMLElement | null = null
  private shownFigure = ""
  private pointer: { x: number; y: number; force: number } | null = null
  private frame = 0
  private last = 0
  private rest = 0
  private clock = 0
  private swept = ""
  private avatarSize = ""
  /** Keeps grains that are on their way off the words. */
  private words = new Cover(18)
  private range = document.createRange()
  private waiting = 0
  private started = false

  constructor(still: boolean) {
    this.still = still
    const { innerWidth: width, innerHeight: height } = window
    const area = width * height
    const count = Math.round(Math.min(36000, Math.max(22000, area / 28)))
    this.count = count
    this.avatar = new Listener(document.createElement("canvas"), count, still)
    this.avatar.driven = true
    const loose = Math.round(Math.min(28000, Math.max(9000, area / 36)))
    this.loose = new Backdrop(document.createElement("canvas"), loose, still)
    this.loose.driven = true
    this.x = new Float32Array(count)
    this.y = new Float32Array(count)
    this.chance = Float32Array.from({ length: count }, Math.random)
    this.turn = Float32Array.from({ length: count }, Math.random)
    this.home = new Array<Entry | null>(count).fill(null)
    this.seen = new Int32Array(count)
    this.locked = new Uint8Array(count)
    this.gait = new Float32Array(count)
  }

  /** `floor` lies under the canvas and takes the colour of the page. */
  attach(canvas: HTMLCanvasElement, floor: HTMLElement) {
    this.canvas = canvas
    this.floor = floor
    this.context = canvas.getContext("2d")
    this.resize(canvas.clientWidth, canvas.clientHeight)
    return () => {
      cancelAnimationFrame(this.frame)
      window.clearTimeout(this.waiting)
      this.frame = 0
      this.canvas = null
      this.floor?.replaceChildren()
      this.floor = null
      this.fronts = []
      this.context = null
      this.image = null
    }
  }

  resize(width: number, height: number) {
    if (!this.canvas || !width || !height) return
    this.width = width
    this.height = height
    this.scale = Math.min(
      window.devicePixelRatio || 1,
      1.5,
      Math.max(1, Math.sqrt(MOST_PIXELS / (width * height)))
    )
    this.canvas.width = Math.round(width * this.scale)
    this.canvas.height = Math.round(height * this.scale)
    this.loose.resize(width, height)
    if (this.still && this.shownFigure) this.loose.finish()
    this.swept = ""
    this.wake()
    this.prepare()
  }

  add(station: Station) {
    const entry: Entry = {
      ...station,
      x: new Float32Array(0),
      y: new Float32Array(0),
      second: new Uint8Array(0),
      width: 0,
      height: 0,
      stale: true,
      version: 0,
    }
    this.entries.push(entry)
    this.wake()
    this.prepare()
    return {
      update: (change: Partial<Station>) => {
        if (change.draw && change.draw !== entry.draw) entry.stale = true
        Object.assign(entry, change)
        this.wake()
        if (entry.stale) this.prepare()
      },
      remove: () => {
        this.entries = this.entries.filter((other) => other !== entry)
        if (this.current === entry) this.current = null
        this.wake()
      },
    }
  }

  /** Works out the shapes further down while nothing else happens, so that the page doesn't
   * stutter on reaching them. */
  private prepare() {
    window.clearTimeout(this.waiting)
    this.waiting = window.setTimeout(() => {
      const next = this.entries.find((entry) => this.unformed(entry))
      if (!next || !this.canvas) return
      this.form(next)
      this.prepare()
    }, 250)
  }

  private unformed({ draw, stale, place, width, height }: Entry) {
    if (!draw || !place.clientWidth || !place.clientHeight) return false
    return stale || width !== place.clientWidth || height !== place.clientHeight
  }

  /** `x` and `y` are pixels of the window; null when the pointer is gone. */
  push(x: number | null, y = 0, force = 1) {
    if (this.still || !this.width) return
    if (x === null) {
      this.pointer = null
      this.avatar.look(0, 0)
      this.avatar.push(null)
      this.loose.push(null)
      return
    }
    this.pointer = { x, y, force }
    this.loose.push(x / this.width, y / this.height, force)
    const avatar = this.entries.find((entry) => !entry.draw)
    if (avatar) {
      const box = avatar.place.getBoundingClientRect()
      const size = plateSide(box.width, box.height)
      const across = (x - box.left) / box.width
      const down = (y - box.top) / box.height
      this.avatar.look(((across - 0.5) * box.width) / size, ((down - 0.45) * box.height) / size)
      if (across > 0 && across < 1 && down > 0 && down < 1) this.avatar.push(across, down, force)
      else this.avatar.push(null)
    }
    this.wake()
  }

  /** The avatar has heard something, and the sand around it is thrown back. */
  react() {
    const avatar = this.entries.find((entry) => !entry.draw)
    if (!avatar || !this.width) return
    const { x, y } = this.middle(avatar)
    this.avatar.react()
    this.loose.burst(x / this.width, y / this.height)
    this.wake()
  }

  wake() {
    this.rest = 0
    if (this.frame || !this.canvas) return
    this.last = performance.now()
    this.frame = requestAnimationFrame(this.tick)
  }

  /** The middle of a shape, in the window. */
  private middle(entry: Entry) {
    const box = entry.place.getBoundingClientRect()
    const x = box.left + box.width / 2
    if (entry.draw) return { x, y: box.top + box.height / 2 }
    const size = plateSide(box.width, box.height) * UNIT
    return { x, y: box.bottom - (FOOT + 0.45) * size }
  }

  private tick = (now: number) => {
    const elapsed = Math.min(50, Math.max(0, now - this.last))
    this.last = now
    this.frame = 0
    const busy = this.step(elapsed / 16.7)
    this.rest = busy ? 0 : this.rest + elapsed / 1000
    if (this.still ? busy : this.rest < REST_AFTER) this.frame = requestAnimationFrame(this.tick)
  }

  /** Which two shapes the page is between, and how far, 0 to 1. */
  private between(): [Entry, Entry, number] | null {
    const line = this.height * LINE
    const stops = this.entries
      .map((entry) => {
        const box = entry.when.getBoundingClientRect()
        return { entry, top: box.top - line, bottom: box.bottom - line, height: box.height }
      })
      .filter((stop) => stop.height > 0)
      .sort((a, b) => a.top - b.top)
    if (!stops.length) return null
    const least = this.height * LEAST
    for (let i = 0; i < stops.length - 1; i++) {
      let from = stops[i].bottom
      let to = stops[i + 1].top
      if (to - from < least) {
        const centre = (from + to) / 2
        from = centre - least / 2
        to = centre + least / 2
      }
      if (from > 0) return [stops[i].entry, stops[i].entry, 0]
      if (to > 0) {
        const share = -from / (to - from)
        return [stops[i].entry, stops[i + 1].entry, share * share * (3 - 2 * share)]
      }
    }
    const { entry } = stops[stops.length - 1]
    return [entry, entry, 0]
  }

  /** Spreads the grains over what a station draws. */
  private form(entry: Entry) {
    const { count, chance } = this
    const { clientWidth: width, clientHeight: height } = entry.place
    entry.stale = false
    entry.width = width
    entry.height = height
    entry.version++
    entry.x = new Float32Array(count)
    entry.y = new Float32Array(count)
    entry.second = new Uint8Array(count)
    const columns = Math.max(1, Math.ceil(width / COARSE))
    const rows = Math.max(1, Math.ceil(height / COARSE))
    const canvas = document.createElement("canvas")
    canvas.width = columns
    canvas.height = rows
    const context = canvas.getContext("2d", { willReadFrequently: true })
    if (!context || !entry.draw) return
    context.scale(columns / width, rows / height)
    context.fillStyle = context.strokeStyle = "#fff"
    entry.draw(context, width, height)
    const { data } = context.getImageData(0, 0, columns, rows)
    // The first `r` rows of a column together, and the first columns together.
    const down = new Float32Array(columns * rows)
    const across = new Float32Array(columns)
    let total = 0
    for (let c = 0; c < columns; c++) {
      let sum = 0
      for (let r = 0; r < rows; r++) {
        sum += data[(r * columns + c) * 4 + 3]
        down[c * rows + r] = sum
      }
      total += sum
      across[c] = total
    }
    if (!total) return
    const find = (sums: Float32Array, from: number, to: number, wanted: number) => {
      while (from < to) {
        const half = (from + to) >> 1
        if (sums[half] > wanted) to = half
        else from = half + 1
      }
      return from
    }
    for (let i = 0; i < count; i++) {
      // Evenly spread, and always in the same order: when a drawing changes a little, every
      // grain moves a little.
      const u = (i * 0.7548776662466927) % 1
      const v = (i * 0.5698402909980532) % 1
      const c = find(across, 0, columns - 1, u * total)
      const first = c * rows
      const r = find(down, first, first + rows - 1, v * down[first + rows - 1]) - first
      entry.x[i] = (c + chance[i]) * COARSE
      entry.y[i] = (r + ((chance[i] * 7919) % 1)) * COARSE
      const at = (r * columns + c) * 4
      entry.second[i] = data[at + 3] && data[at + 1] < 128 ? 1 : 0
    }
  }

  /** Keeps the loose sand off anything to be read. */
  private sweep(avatar: Entry | null) {
    const root = this.entries[0]?.place.closest("[data-sand]")
    if (!root) return
    const clearings: Clearing[] = []
    const add = (box: DOMRect) => {
      if (box.bottom < -60 || box.top > this.height + 60 || !box.width) return
      clearings.push({ x: box.left, y: box.top, width: box.width, height: box.height })
    }
    for (const element of root.querySelectorAll("[data-clear]")) {
      if (element.childElementCount) {
        add(element.getBoundingClientRect())
        continue
      }
      // Words often fill less than their box, so each line counts by itself.
      this.range.selectNodeContents(element)
      for (const line of this.range.getClientRects()) add(line)
    }
    const words = clearings.slice()
    for (const entry of this.entries) if (entry.draw) add(entry.place.getBoundingClientRect())
    if (avatar) {
      const box = avatar.place.getBoundingClientRect()
      const size = plateSide(box.width, box.height) * UNIT
      const x = box.left + box.width / 2
      const neck = box.bottom - FOOT * size
      clearings.push(
        {
          x: x - 0.6 * size,
          y: neck - 1.12 * size,
          width: 1.2 * size,
          height: 1.2 * size,
          oval: true,
        },
        { x: x - 0.62 * size, y: neck - 0.1 * size, width: 1.24 * size, height: size, oval: true }
      )
    }
    const key = clearings.map((c) => `${c.x | 0},${c.y | 0},${c.width | 0},${c.height | 0}`).join()
    if (key === this.swept) return
    this.swept = key
    this.loose.clear(clearings)
    this.words.sweep(this.width, this.height, words)
  }

  /** Takes on the figure of the section that has been reached, and its colour once the reader
   * stays there. Says whether that is still to come. */
  private arrive(entry: Entry, time: number): boolean {
    if (entry !== this.current) this.stay = 0
    this.current = entry
    this.stay += time / 60
    const { inks, figure } = entry
    const shape = JSON.stringify(figure)
    if (shape !== this.shownFigure) {
      this.shownFigure = shape
      this.loose.setFigure(figure)
      if (this.still) this.loose.finish()
    }
    const top = this.fronts.at(-1)
    if (top && JSON.stringify(top.inks) === JSON.stringify(inks)) return false
    // One colour at a time: the next waits until the last has covered the page.
    const busy = this.stay < STAY || this.fronts.length > 1
    if (this.started && !this.still && busy) return true
    this.launch(entry)
    return false
  }

  /** Sends the colours of a section out over the page from its shape. */
  private launch(entry: Entry) {
    const { inks } = entry
    const top = this.fronts.at(-1)
    const { ground } = inks
    const repaint = top?.inks.ground.plate !== ground.plate
    if (!top || this.still || !this.started) {
      this.fronts = [{ inks, x: 0, y: 0, far: 0, radius: Infinity, age: 0, layer: null }]
      if (this.floor) this.floor.style.backgroundColor = ground.plate
      if (repaint) this.onGround?.(ground, () => 0)
      return
    }
    const at = this.middle(entry)
    const x = Math.min(this.width, Math.max(0, at.x))
    const y = Math.min(this.height, Math.max(0, at.y))
    const far = Math.hypot(Math.max(x, this.width - x), Math.max(y, this.height - y))
    let layer: HTMLElement | null = null
    if (repaint && this.floor) {
      layer = document.createElement("div")
      layer.style.cssText = `position:absolute;inset:0;clip-path:circle(0);background:${ground.plate}`
      this.floor.append(layer)
    }
    this.fronts.push({ inks, x, y, far, radius: 0, age: 0, layer })
    if (repaint) {
      this.onGround?.(ground, (px, py) => {
        const share = Math.min(1, Math.hypot(px - x, py - y) / far)
        return (SPREAD_MS * Math.acos(1 - 2 * share)) / Math.PI
      })
    }
  }

  /** Moves the colours on. */
  private spread(time: number) {
    for (const front of this.fronts) {
      if (front.radius === Infinity) continue
      front.age += time * 16.7
      const share = Math.min(1, front.age / SPREAD_MS)
      front.radius = (front.far * (1 - Math.cos(Math.PI * share))) / 2
      if (front.layer) {
        front.layer.style.clipPath = `circle(${front.radius}px at ${front.x}px ${front.y}px)`
      }
      if (share === 1) front.radius = Infinity
    }
    // Whatever lies under a colour that covers the page is done with.
    const whole = this.fronts.findLastIndex(({ radius }) => radius === Infinity)
    const [covering] = this.fronts.splice(0, whole + 1).slice(-1)
    if (!covering) return
    this.fronts.unshift(covering)
    if (whole > 0 || covering.layer) {
      if (this.floor) this.floor.style.backgroundColor = covering.inks.ground.plate
      const kept = new Set(this.fronts.map(({ layer }) => layer))
      covering.layer?.remove()
      covering.layer = null
      for (const layer of [...(this.floor?.children ?? [])]) {
        if (!kept.has(layer as HTMLElement)) layer.remove()
      }
    }
  }

  /** Whether anything still moves. */
  private step(time: number): boolean {
    const stretch = this.width ? this.between() : null
    if (!stretch) return false
    const { still, count, x, y, chance, turn, home, seen, locked, gait } = this
    const [first, second] = stretch
    const share = still ? Math.round(stretch[2]) : stretch[2]
    this.clock += time / 60

    // It has to go a little past the middle, so that the colour never flickers.
    const { current } = this
    const settled = current === first ? share > 0.6 : current === second ? share > 0.4 : share > 0.5
    const waiting = this.arrive(settled ? second : first, time)
    this.spread(time)
    const entry = this.current!

    let formed = false
    for (const one of [first, second]) {
      if (!this.unformed(one)) continue
      this.form(one)
      formed = true
    }

    const avatar = !first.draw ? first : !second.draw ? second : null
    this.sweep(entry.draw ? null : avatar)
    const level = still ? 0 : (this.level?.() ?? 0)
    const jump = level * 5 * sandStrength()
    const ease = still ? 1 : 1 - Math.exp(-0.1 * time)
    this.loose.agitation = entry.agitation
    this.loose.level = still ? null : entry.draw ? () => level * 0.35 : this.avatarLevel
    this.loose.density += (entry.density - this.loose.density) * ease
    const dust = this.loose.advance(still ? 0 : time)

    const boxes = [first, second].map((one) => one.place.getBoundingClientRect())
    let person: ReturnType<Listener["advance"]> | null = null
    let present = false
    if (avatar) {
      const box = boxes[avatar === first ? 0 : 1]
      const size = `${Math.round(box.width)} ${Math.round(box.height)}`
      if (size !== this.avatarSize) {
        this.avatarSize = size
        this.avatar.resize(box.width, box.height)
        if (still) this.avatar.finish()
      }
      person = this.avatar.advance(still ? 0 : time)
      present = box.bottom > 0 && box.top < this.height
    }

    // Every pixel afresh: writing them is many times faster than a fillRect for every grain.
    const { context, canvas, scale } = this
    if (!context || !canvas) return false
    const { width, height } = canvas
    if (this.image?.width !== width || this.image.height !== height) {
      this.image = context.createImageData(width, height)
      this.pixels = new Uint32Array(this.image.data.buffer)
    }
    const { pixels } = this
    pixels.fill(0)
    const grain = Math.max(2, Math.round(1.4 * scale))
    const dot = (left: number, top: number, ink: number) => {
      const px = (left * scale) | 0
      const py = (top * scale) | 0
      if (px < 0 || py < 0 || px > width - grain || py > height - grain) return
      for (let r = 0; r < grain; r++) {
        const start = (py + r) * width + px
        for (let c = 0; c < grain; c++) pixels[start + c] = ink
      }
    }
    const paints = this.fronts.map(({ inks, x, y, radius }) => ({
      x,
      y,
      square: radius * radius,
      strong: packed(channels(inks.shape)),
      other: packed(channels(inks.accent)),
      faint: packed(channels(inks.loose), entry.draw ? 140 : 178),
    }))
    const paintAt = (left: number, top: number) => {
      let i = paints.length - 1
      while (i > 0 && (left - paints[i].x) ** 2 + (top - paints[i].y) ** 2 > paints[i].square) i--
      return paints[i]
    }
    for (let i = 0; i < dust.x.length; i++) {
      if (!dust.shown![i]) continue
      const left = dust.x[i] * this.width
      const top = dust.y[i] * this.height
      dot(left, top, paintAt(left, top).faint)
    }

    const finger = this.pointer
    const pair = [first, second]
    let flying = 0
    for (let i = 0; i < count; i++) {
      const which = turn[i] < share ? 1 : 0
      const own = pair[which]
      const box = boxes[which]
      if (home[i] !== own || seen[i] !== own.version) {
        // A grain on its way to the same shape only changes course.
        gait[i] = home[i] === own ? Math.max(0.35, gait[i]) : 0
        home[i] = own
        seen[i] = own.version
        locked[i] = 0
      }
      let toX: number
      let toY: number
      let shown = 1
      if (own.draw) {
        toX = box.left + own.x[i]
        toY = box.top + own.y[i]
        if (own.blur) {
          const far = own.blur * Math.min(box.width, box.height) * 0.4
          toX += (turn[i] - 0.5 + 0.1 * Math.sin(this.clock * (1 + chance[i]) + i)) * far
          toY += (chance[i] - 0.5 + 0.1 * Math.cos(this.clock * (1 + turn[i]) + i)) * far
        }
        if (level) {
          toX += (Math.random() - 0.5) * jump
          toY += (Math.random() - 0.5) * jump
        }
      } else {
        toX = box.left + person!.x[i] * box.width
        toY = box.top + person!.y[i] * box.height
        shown = person!.shown![i]
      }

      if (still || !this.started || locked[i]) {
        x[i] = toX
        y[i] = toY
        locked[i] = 1
      } else {
        gait[i] = Math.min(1, gait[i] + (0.012 + 0.03 * chance[i]) * time)
        const pull = 1 - Math.exp(-(0.05 + 0.13 * chance[i]) * gait[i] * time)
        const dx = toX - x[i]
        const dy = toY - y[i]
        // To one side as well, so that they pour rather than fly in straight lines.
        const aside = (turn[i] - 0.5) * 0.9 * pull
        x[i] += dx * pull - dy * aside
        y[i] += dy * pull + dx * aside
        if (Math.abs(dx) + Math.abs(dy) < 1.2) locked[i] = 1
        else {
          flying++
          shown = chance[i] < this.words.at(x[i] / this.width, y[i] / this.height) ? 1 : 0
        }
      }
      if (finger && own.draw) {
        const dx = x[i] - finger.x
        const dy = y[i] - finger.y
        const near = dx * dx + dy * dy
        if (near < REACH * REACH) {
          const gap = Math.sqrt(near) + 0.01
          const shove = ((REACH - gap) / gap) * 0.3 * finger.force * time
          x[i] += dx * shove
          y[i] += dy * shove
          locked[i] = 0
          gait[i] = 0.3
        }
      }
      if (!shown) continue
      const paint = paintAt(x[i], y[i])
      dot(x[i], y[i], own.draw && own.second[i] ? paint.other : paint.strong)
    }
    context.putImageData(this.image, 0, 0)
    this.started = true
    if (still) return formed
    return (
      present ||
      flying > count * 0.002 ||
      waiting ||
      this.fronts.length > 1 ||
      level > 0.01 ||
      entry.blur > 0 ||
      entry.agitation > 0.02 ||
      !!finger
    )
  }
}
