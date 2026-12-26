import { buildField, figureFor, groundFor } from "@/lib/chladni"

/** Sand that carries a find: it leaves the avatar and comes down as the song's figure. */

export interface Point {
  x: number
  y: number
}

/** Some of the grains of a figure made of sand, in pixels of the window. */
export type SandSource = (count: number) => Point[]

interface Flight {
  to: HTMLElement
  /** When it left, and how far the page was scrolled then. */
  start: number
  scrollX: number
  scrollY: number
  middle: Point
  lasts: number
  inks: [color: string, grains: Grain[]][]
}

interface Grain extends Point {
  /** Where it lands, as shares of the target. */
  toX: number
  toY: number
  wait: number
  takes: number
  /** How far it strays, and from which side. */
  stray: number
  phase: number
}

const GRAIN = 2
/** The first grains leave at once; the outermost wait this long. */
const SPREAD_MS = 550
const TAKES_MS = 850
/** Then the real picture shows through as the grains fade. */
const FADE_MS = 280

/** The points of a song's lines, as shares of its print. */
function lines(id: string): Point[] {
  const { value, columns, rows } = buildField(figureFor(id), 1, 110)
  const points: Point[] = []
  value.forEach((height, i) => {
    if (Math.abs(height) < 0.2) {
      points.push({ x: ((i % columns) + 0.5) / columns, y: (Math.floor(i / columns) + 0.5) / rows })
    }
  })
  return points
}

/** Where an element is in the window, leaving out how it is being animated. */
function boxOf(element: HTMLElement) {
  const around = element.offsetParent?.getBoundingClientRect()
  return {
    x: (around?.x ?? 0) + element.offsetLeft,
    y: (around?.y ?? 0) + element.offsetTop,
    width: element.offsetWidth,
    height: element.offsetHeight,
  }
}

/** 0 for something in the window, otherwise how many pixels it is outside. */
export function outOfView(element: HTMLElement) {
  const { y, height } = boxOf(element)
  return Math.max(0, -y - height / 2, y + height / 2 - window.innerHeight)
}

let flights: Flight[] = []
let canvas: HTMLCanvasElement | null = null
let frame = 0

function draw(now: number) {
  flights = flights.filter((f) => f.to.isConnected && now - f.start < f.lasts + FADE_MS)
  if (!canvas || !flights.length) {
    canvas?.remove()
    canvas = null
    frame = 0
    return
  }
  frame = requestAnimationFrame(draw)
  const context = canvas.getContext("2d")
  if (!context) return
  const scale = Math.min(2, window.devicePixelRatio || 1)
  const width = document.documentElement.clientWidth
  const height = window.innerHeight
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale)
    canvas.height = Math.round(height * scale)
  }
  context.setTransform(scale, 0, 0, scale, 0, 0)
  context.clearRect(0, 0, width, height)

  for (const { to, start, scrollX, scrollY, middle, lasts, inks } of flights) {
    const time = now - start
    // It lands on its place even if the page is scrolled meanwhile.
    const box = boxOf(to)
    const movedX = scrollX - window.scrollX
    const movedY = scrollY - window.scrollY
    const fromX = middle.x + movedX
    const fromY = middle.y + movedY
    const endX = box.x + box.width / 2
    const endY = box.y + box.height / 2
    // Over the words when it goes across, and beside them when it goes down, or up on a phone.
    const lift = endY > fromY + 120 ? 0 : 0.35 * Math.abs(endX - fromX)
    const up = fromY - endY > Math.abs(endX - fromX)
    const overX = up ? width * 1.25 : fromX + (endX - fromX) * 0.25
    const overY = endY - lift
    context.globalAlpha = Math.min(1, Math.max(0, 1 - (time - lasts) / FADE_MS))
    for (const [color, grains] of inks) {
      context.fillStyle = color
      for (const grain of grains) {
        const t = Math.min(1, (time - grain.wait) / grain.takes)
        if (t <= 0) continue
        const along = t * t * (3 - 2 * t)
        const back = 1 - along
        const loose = grain.stray * Math.sin(along * Math.PI)
        const x =
          back * back * (grain.x + movedX) +
          2 * back * along * overX +
          along * along * (box.x + grain.toX * box.width) +
          loose * Math.cos(grain.phase + along * 4)
        const y =
          back * back * (grain.y + movedY) +
          2 * back * along * overY +
          along * along * (box.y + grain.toY * box.height) +
          loose * Math.sin(grain.phase + along * 4)
        context.fillRect(x - GRAIN / 2, y - GRAIN / 2, GRAIN, GRAIN)
      }
    }
  }
}

/** Sends sand to `to`, which stays unseen until it has landed. If anything goes wrong on the
 * way, it is simply there. */
export function flySand({
  from,
  to,
  id,
  as,
  plain,
}: {
  from: SandSource
  to: HTMLElement
  /** The song it is for. */
  id: string
  /** The song's figure, or a block filled with its colour. */
  as: "figure" | "block"
  /** The share of grains in the colour of the plate rather than of its sand. They fill the
   * plate, and can be seen where the sand's own colour can't. */
  plain: number
}) {
  const { width, height } = boxOf(to)
  if (!width || !height) return
  const count = Math.round(Math.min(2200, Math.max(300, (width * height) / 9)))
  const starts = from(count)
  if (!starts.length) return
  const { plate, sand } = groundFor(id)
  const figure = as === "figure" ? lines(id) : []
  const grains = Array.from({ length: count }, (_, i): Grain & { plain: boolean } => {
    const isPlain = Math.random() < plain
    const spot = figure.length && !isPlain && figure[Math.floor(Math.random() * figure.length)]
    const { x: toX, y: toY } = spot || { x: Math.random(), y: Math.random() }
    // Grows from the middle of a figure, and along a block.
    const order = as === "figure" ? Math.hypot(toX - 0.5, toY - 0.5) / 0.71 : toX
    return {
      ...starts[i % starts.length],
      toX,
      toY,
      wait: order * SPREAD_MS + Math.random() * 180,
      takes: TAKES_MS * (0.85 + 0.3 * Math.random()),
      stray: 46 * Math.random() ** 2,
      phase: Math.random() * Math.PI * 2,
      plain: isPlain,
    }
  })
  const lasts = Math.max(...grains.map((g) => g.wait + g.takes))
  flights.push({
    to,
    start: performance.now(),
    scrollX: window.scrollX,
    scrollY: window.scrollY,
    middle: {
      x: starts.reduce((sum, p) => sum + p.x, 0) / starts.length,
      y: starts.reduce((sum, p) => sum + p.y, 0) / starts.length,
    },
    lasts,
    inks: [
      [plate, grains.filter((g) => g.plain)],
      [sand, grains.filter((g) => !g.plain)],
    ],
  })
  const total = lasts + FADE_MS
  to.animate(
    [{ opacity: 0 }, { opacity: 0, offset: (lasts - FADE_MS) / total }, { opacity: 1 }],
    total
  )
  if (!canvas) {
    canvas = document.createElement("canvas")
    canvas.setAttribute("aria-hidden", "true")
    // Over the page, under its bars and dialogs.
    canvas.className = "pointer-events-none fixed inset-0 z-20 h-full w-full"
    document.body.append(canvas)
  }
  if (!frame) frame = requestAnimationFrame(draw)
}
