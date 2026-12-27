import { buildField, type Field, type Figure } from "@/lib/chladni"
import { sandStrength } from "@/lib/preferences"

/** Seconds a plate keeps moving once nothing disturbs it. */
const REST_AFTER = 4

/** Six hex digits as a pixel. */
function inkOf(color: string) {
  const hex = parseInt(color.slice(1), 16)
  return 0xff000000 | ((hex & 255) << 16) | (hex & 0xff00) | (hex >> 16)
}

/** Loose sand on a plate. Every grain walks to the nearest line of the figure;
 * shaking the plate or dragging across it knocks the grains away again. */
export class Sand {
  /** 0 lies still on the figure, 1 never settles. */
  agitation = 0
  /** How loud the plate is being played, 0 to 1. */
  level: (() => number) | null = null
  /** Six hex digits. */
  color = "#000000"

  /** Another colour, right of `left` and below `top`, in shares of the plate. */
  beside: { color: string; left: number; top: number } | null = null

  /** Something else moves it on, with `advance`, and draws it. */
  driven = false

  /** The most canvas pixels to use for each pixel of the page. */
  protected sharpest = 2
  protected x: Float32Array
  protected y: Float32Array
  /** Which grains to draw; all of them if null. */
  protected shown: Uint8Array | null = null
  protected canvas: HTMLCanvasElement
  protected still: boolean
  protected pointer: { x: number; y: number; force: number } | null = null
  /** Where each grain returns to after it was moved: spread evenly over the plate. */
  private homeX: Float32Array
  private homeY: Float32Array
  /** Which grains are on their way there. */
  private loose: Uint8Array
  private field: Field | null = null
  private figure: Figure | null = null
  private context: CanvasRenderingContext2D | null
  private image: ImageData | null = null
  private pixels = new Uint32Array(0)
  private frame = 0
  private last = 0
  private rest = 0
  private visible = true

  constructor(canvas: HTMLCanvasElement, grains: number, still: boolean) {
    this.canvas = canvas
    this.still = still
    this.context = canvas.getContext("2d")
    this.x = Float32Array.from({ length: grains }, Math.random)
    this.y = Float32Array.from({ length: grains }, Math.random)
    this.homeX = this.x.slice()
    this.homeY = this.y.slice()
    this.loose = new Uint8Array(grains)
  }

  setFigure(figure: Figure) {
    if (this.figure) this.loosen()
    this.figure = figure
    this.build()
  }

  resize(width: number, height: number) {
    const scale = Math.min(window.devicePixelRatio || 1, this.sharpest)
    this.canvas.width = Math.max(1, Math.round(width * scale))
    this.canvas.height = Math.max(1, Math.round(height * scale))
    this.build()
  }

  setVisible(visible: boolean) {
    this.visible = visible
    if (visible) this.wake()
    else this.stop()
  }

  /** Sand settles on the nearest line. Unless it first spreads out again, every change would
   * leave some lines emptier and others fuller. */
  protected loosen() {
    this.loose.fill(1)
  }

  /** Throws the sand into the air. */
  scatter(force = 1) {
    for (let i = 0; i < this.x.length; i++) {
      this.x[i] = this.bound(this.x[i] + (Math.random() - 0.5) * force)
      this.y[i] = this.bound(this.y[i] + (Math.random() - 0.5) * force)
    }
    this.wake()
  }

  /** `x` and `y` are shares of the plate; null lifts the finger. */
  push(x: number | null, y = 0, force = 1) {
    if (this.still) return
    this.pointer = x === null ? null : { x, y, force }
    this.wake()
  }

  /** Moves the sand on by `time` sixtieths of a second, and says where it is, in shares of
   * the plate. */
  advance(time: number) {
    this.step(time)
    return { x: this.x, y: this.y, shown: this.shown }
  }

  /** Goes straight to where the sand ends up. */
  finish() {
    this.settle()
  }

  wake() {
    this.rest = 0
    if (this.driven) return
    if (this.still) {
      this.settle()
      this.draw()
    } else if (!this.frame && this.visible) {
      this.last = performance.now()
      this.frame = requestAnimationFrame(this.tick)
    }
  }

  stop() {
    cancelAnimationFrame(this.frame)
    this.frame = 0
  }

  /** Where the sand ends up, without the way there. */
  protected settle() {
    for (let i = 0; i < 160; i++) this.step(1)
  }

  protected build() {
    if (!this.figure || this.canvas.width < 2) return
    this.field = buildField(this.figure, this.canvas.width / this.canvas.height, 150)
    this.wake()
  }

  protected bound(value: number) {
    return value < 0 ? -value % 1 : value > 1 ? 1 - ((value - 1) % 1) : value
  }

  private tick = (now: number) => {
    // A frame's time can fall just before the wake that asked for it.
    const elapsed = Math.min(50, Math.max(0, now - this.last))
    this.last = now
    this.step(elapsed / 16.7)
    this.draw()
    this.rest = this.busy() ? 0 : this.rest + elapsed / 1000
    this.frame = this.rest < REST_AFTER ? requestAnimationFrame(this.tick) : 0
  }

  protected busy(): boolean {
    return this.agitation > 0.02 || !!this.pointer || (this.level?.() ?? 0) > 0.01
  }

  /** Moves the sand on by `time` sixtieths of a second. */
  protected step(time: number) {
    const field = this.field
    if (!field) return
    const { columns, rows, stepX, stepY, value } = field
    const aspect = this.canvas.width / this.canvas.height
    const level = this.level?.() ?? 0
    const strength = sandStrength()
    const pull = 0.075 * (1 - this.agitation * Math.min(1, strength)) * time
    const shimmer = 0.0048 * (0.4 + 0.6 * strength) * Math.sqrt(time)
    const shake = (this.agitation ** 2 * 0.055 + level * 0.05) * strength * Math.sqrt(time)
    const wide = Math.max(1, aspect)
    const tall = Math.max(1, 1 / aspect)
    const finger = this.pointer
    const reach = 0.13
    const { homeX, homeY, loose } = this
    const back = 1 - Math.exp(-0.07 * time)
    for (let i = 0; i < this.x.length; i++) {
      let x = this.x[i]
      let y = this.y[i]
      const at =
        Math.min(rows - 1, (y * rows) | 0) * columns + Math.min(columns - 1, (x * columns) | 0)
      // The plate moves most between the lines, so that is where sand jumps.
      const jump = shimmer + shake * Math.min(1, Math.abs(value[at]) + 0.12)
      x += ((Math.random() - 0.5) * jump) / wide
      y += ((Math.random() - 0.5) * jump) / tall
      const homeward =
        loose[i] &&
        !(
          finger &&
          Math.hypot((homeX[i] - finger.x) * wide, (homeY[i] - finger.y) * tall) < reach * 1.2
        )
      if (homeward) {
        x += (homeX[i] - x) * back
        y += (homeY[i] - y) * back
        if (Math.abs(homeX[i] - x) + Math.abs(homeY[i] - y) < 0.02) loose[i] = 0
      } else {
        x += stepX[at] * pull
        y += stepY[at] * pull
      }
      if (finger) {
        const dx = (x - finger.x) * wide
        const dy = (y - finger.y) * tall
        const near = dx * dx + dy * dy
        if (near < reach * reach) {
          const distance = Math.sqrt(near) + 0.001
          const shove = ((reach - distance) / distance) * 0.16 * finger.force * time
          x += (dx * shove) / wide
          y += (dy * shove) / tall
          loose[i] = 1
        }
      }
      this.x[i] = this.bound(x)
      this.y[i] = this.bound(y)
    }
  }

  draw() {
    const { context, canvas } = this
    if (!context) return
    const { width, height } = canvas
    if (this.image?.width !== width || this.image.height !== height) {
      this.image = context.createImageData(width, height)
      this.pixels = new Uint32Array(this.image.data.buffer)
    }
    // Writing pixels is many times faster than a fillRect for every grain.
    const { pixels, shown } = this
    const size = Math.max(
      this.sharpest < 1 ? 1 : 2,
      Math.round(Math.min(window.devicePixelRatio || 1, this.sharpest) * 1.4)
    )
    const ink = inkOf(this.color)
    const { beside } = this
    const second = beside ? inkOf(beside.color) : ink
    const seam = beside ? beside.left * width : Infinity
    const from = beside ? beside.top * height : 0
    pixels.fill(0)
    for (let i = 0; i < this.x.length; i++) {
      if (shown && !shown[i]) continue
      const left = Math.min(width - size, (this.x[i] * width) | 0)
      const top = Math.min(height - size, (this.y[i] * height) | 0)
      const own = left >= seam && top >= from ? second : ink
      for (let y = 0; y < size; y++) {
        const start = (top + y) * width + left
        for (let x = 0; x < size; x++) pixels[start + x] = own
      }
    }
    context.putImageData(this.image, 0, 0)
  }
}
