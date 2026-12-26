import { Sand } from "@/lib/sand"

/** Part of the page to keep free of sand, in page pixels. */
export interface Clearing {
  x: number
  y: number
  width: number
  height: number
  /** An oval instead of a box. */
  oval?: boolean
}

/** Pixels between the points where clearings are worked out. */
const CELL = 12

/** The share of the sand that shows at each point of a page with clearings. */
export class Cover {
  private soft: number
  private share = new Float32Array(1).fill(1)
  private columns = 1
  private rows = 1

  /** `soft`: pixels over which the sand thins out around a clearing. */
  constructor(soft: number) {
    this.soft = soft
  }

  sweep(wide: number, tall: number, clearings: Clearing[]) {
    const { soft } = this
    this.columns = Math.max(1, Math.ceil(wide / CELL))
    this.rows = Math.max(1, Math.ceil(tall / CELL))
    this.share = new Float32Array(this.columns * this.rows).fill(1)
    for (const { x, y, width, height, oval } of clearings) {
      const left = Math.max(0, Math.floor((x - soft) / CELL))
      const right = Math.min(this.columns, Math.ceil((x + width + soft) / CELL))
      const bottom = Math.min(this.rows, Math.ceil((y + height + soft) / CELL))
      for (let r = Math.max(0, Math.floor((y - soft) / CELL)); r < bottom; r++) {
        for (let c = left; c < right; c++) {
          const i = r * this.columns + c
          const dx = Math.abs((c + 0.5) * CELL - x - width / 2)
          const dy = Math.abs((r + 0.5) * CELL - y - height / 2)
          const gap = oval
            ? (Math.hypot(dx / (width / 2), dy / (height / 2)) - 1) * (Math.min(width, height) / 2)
            : Math.hypot(Math.max(0, dx - width / 2), Math.max(0, dy - height / 2))
          this.share[i] = Math.min(this.share[i], Math.max(0, gap / soft) ** 1.5)
        }
      }
    }
  }

  /** `x` and `y` are shares of the page. */
  at(x: number, y: number) {
    const column = Math.max(0, Math.min(this.columns - 1, (x * this.columns) | 0))
    const row = Math.max(0, Math.min(this.rows - 1, (y * this.rows) | 0))
    return this.share[row * this.columns + column]
  }
}

/** Sand over a whole page, swept away from whatever has to be read. */
export class Backdrop extends Sand {
  private speedX: Float32Array
  private speedY: Float32Array
  private chance: Float32Array
  /** Sixtieths of a second since the last burst. */
  private since = 1000
  private clearings: Clearing[] = []
  private room = { width: 1, height: 1 }
  private cover = new Cover(44)
  /** The share of the sand that shows away from the clearings. */
  density = 1

  constructor(canvas: HTMLCanvasElement, grains: number, still: boolean) {
    super(canvas, grains, still)
    // Grains two pixels wide look the same drawn at half size, for a quarter of the work.
    this.sharpest = 0.5
    this.speedX = new Float32Array(grains)
    this.speedY = new Float32Array(grains)
    this.chance = Float32Array.from({ length: grains }, Math.random)
    this.shown = new Uint8Array(grains).fill(1)
  }

  resize(width: number, height: number) {
    this.room = { width, height }
    this.sweep()
    super.resize(width, height)
  }

  clear(clearings: Clearing[]) {
    this.clearings = clearings
    this.sweep()
    this.wake()
  }

  /** Throws the sand away from a point, given as shares of the page. */
  burst(x: number, y: number) {
    if (this.still) return
    this.since = 0
    this.loosen()
    for (let i = 0; i < this.x.length; i++) {
      const dx = this.x[i] - x + (Math.random() - 0.5) * 0.08
      const dy = this.y[i] - y + (Math.random() - 0.5) * 0.08
      const kick = (0.01 + Math.random() * 0.035) / (Math.hypot(dx, dy) + 0.12)
      this.speedX[i] = dx * kick
      this.speedY[i] = dy * kick
    }
    this.wake()
  }

  private sweep() {
    this.cover.sweep(this.room.width, this.room.height, this.clearings)
  }

  protected step(time: number) {
    this.since += time
    if (this.since < 90) {
      const drag = Math.exp(-0.06 * time)
      for (let i = 0; i < this.x.length; i++) {
        const x = this.x[i] + this.speedX[i] * time
        const y = this.y[i] + this.speedY[i] * time
        if (x < 0 || x > 1) this.speedX[i] *= -1
        if (y < 0 || y > 1) this.speedY[i] *= -1
        this.x[i] = this.bound(x)
        this.y[i] = this.bound(y)
        this.speedX[i] *= drag
        this.speedY[i] *= drag
      }
    }
    // Hangs in the air for a moment before the figure pulls it in.
    if (this.since > 12) super.step(time)
    const { cover, chance, density } = this
    const shown = this.shown!
    for (let i = 0; i < this.x.length; i++) {
      shown[i] = chance[i] < cover.at(this.x[i], this.y[i]) * density ? 1 : 0
    }
  }
}
