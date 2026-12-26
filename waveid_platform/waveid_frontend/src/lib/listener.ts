import { sandStrength } from "@/lib/preferences"
import { Sand } from "@/lib/sand"

/** A head and shoulders in headphones, made of sand. It nods to a beat, looks at the
 * pointer, and lifts its head when it recognises something. */

type Point = [x: number, y: number, z: number]
type Surface = (u: number, v: number) => Point

const BODY = 0
const NECK = 1
const HEAD = 2
const PHONES = 3
/** The sound going into the headphones. */
const SOUND = 4

const EAR: Point = [0.335, 0.45, 0]
/** What the head turns about. */
const PIVOT = 0.12
/** The size of the figure, as a share of its plate's shorter side. */
export const UNIT = 0.6
/** How much wider than its plate the canvas is, so that sound has room on both sides. */
export const SPREAD = 1.36
/** How far below the neck the plate ends, in the figure's own size. */
export const FOOT = 0.7
const TAU = Math.PI * 2
/** Beats a sound takes to reach the ear. */
const ARCS = 3
/** Sways this slowly without a beat to follow. */
const NO_BEAT = 34
/** The share of a beat it takes the head to go down. */
const DOWN = 0.14
/** Seconds the sand trails behind the head. */
const TRAIL = 0.06

/** A smooth curve through points sorted by falling `y`. */
function curve(points: [y: number, value: number][], y: number): number {
  let i = 1
  while (i < points.length - 1 && points[i][0] > y) i++
  const [y1, a] = points[i - 1]
  const [y2, b] = points[i]
  const before = points[i - 2]?.[1] ?? a
  const after = points[i + 1]?.[1] ?? b
  const t = Math.min(1, Math.max(0, (y1 - y) / (y1 - y2)))
  return (
    a +
    0.5 *
      t *
      (b - before + t * (2 * before - 5 * a + 4 * b - after + t * (3 * (a - b) + after - before)))
  )
}

const WIDTH: [number, number][] = [
  [0.02, 0.135],
  [-0.05, 0.175],
  [-0.12, 0.28],
  [-0.19, 0.42],
  [-0.26, 0.54],
  [-0.34, 0.62],
  [-0.46, 0.66],
  [-0.62, 0.67],
  [-0.9, 0.65],
]
const DEPTH: [number, number][] = [
  [0.02, 0.135],
  [-0.12, 0.17],
  [-0.34, 0.25],
  [-0.9, 0.28],
]

const body: Surface = (u, v) => {
  const y = 0.02 - 0.92 * u
  const turn = (v * 1.2 - 0.1) * Math.PI
  return [curve(WIDTH, y) * Math.cos(turn), y, curve(DEPTH, y) * Math.sin(turn)]
}
const neck: Surface = (u, v) => [
  0.132 * Math.cos(v * TAU),
  0.24 - 0.26 * u,
  0.132 * Math.sin(v * TAU),
]
const head: Surface = (u, v) => {
  const down = Math.cos(u * Math.PI)
  const jaw = 1 - 0.27 * Math.max(0, -down) ** 1.4
  const round = Math.sin(u * Math.PI) * jaw
  const x = 0.295 * round * Math.cos(v * TAU)
  const y = 0.46 + 0.36 * down
  const front = Math.sin(v * TAU)
  // A nose, so that you can tell which way it faces.
  const nose = front > 0 ? 0.1 * Math.exp(-((x / 0.045) ** 2) - ((y - 0.41) / 0.085) ** 2) : 0
  return [x, y, 0.315 * round * front + nose]
}
const cup =
  (side: number): Surface =>
  (u, v) => [
    side * EAR[0] + 0.078 * Math.cos(u * Math.PI),
    EAR[1] + 0.155 * Math.sin(u * Math.PI) * Math.sin(v * TAU),
    0.14 * Math.sin(u * Math.PI) * Math.cos(v * TAU),
  ]
const band: Surface = (u, v) => {
  const along = u * Math.PI
  const out = 1 + 0.055 * Math.cos(v * TAU)
  return [
    0.345 * out * Math.cos(along),
    0.48 + 0.405 * out * Math.sin(along),
    0.055 * Math.sin(v * TAU),
  ]
}

function across(surface: Surface, u: number, v: number): Point {
  const step = 0.004
  const at = surface(u, v)
  const a = surface(Math.min(1, u + step), v)
  const b = surface(u, v + step)
  const [ax, ay, az] = [a[0] - at[0], a[1] - at[1], a[2] - at[2]]
  const [bx, by, bz] = [b[0] - at[0], b[1] - at[1], b[2] - at[2]]
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
}

/** The shorter side of the plate on a canvas of this size. */
export function plateSide(width: number, height: number) {
  return Math.min(width / SPREAD, height)
}

export class Listener extends Sand {
  /** Beats per minute; null for none. */
  bpm: number | null = null
  /** How far through a beat the sound playing is, 0 to 1; null if that isn't known. */
  follow: (() => number | null) | null = null
  /** Nothing left to listen to: it stops moving, but still looks at the pointer. */
  resting = false

  private count: number
  private part: Uint8Array
  /** Place and direction of each grain on the figure at rest. */
  private place: Float32Array
  private facing: Float32Array
  /** Distance to the nearer ear. */
  private fromEar: Float32Array
  private chance: Float32Array
  private towards = { x: 0, y: 0 }
  private yaw = 0
  private pitch = 0
  private pace = NO_BEAT
  private keen = 0
  private beat = 0
  private clock = 0
  /** Sixtieths of a second since the sand began to gather. */
  private since = 0
  /** Seconds since it last recognised something. */
  private glad = 100
  /** How strongly the beat lands right now, 0 to 1. */
  private hit = 0
  /** How much sound is arriving, 0 to 1. */
  private open = 0
  private near = new Float32Array(0)
  /** Where each grain is heading, and how far forward. */
  private aimX: Float32Array
  private aimY: Float32Array
  private depth: Float32Array

  constructor(canvas: HTMLCanvasElement, grains: number, still: boolean) {
    super(canvas, grains, still)
    this.count = grains
    this.part = new Uint8Array(grains)
    this.place = new Float32Array(grains * 3)
    this.facing = new Float32Array(grains * 3)
    this.fromEar = new Float32Array(grains)
    this.chance = Float32Array.from({ length: grains }, Math.random)
    this.shown = new Uint8Array(grains)
    this.aimX = new Float32Array(grains)
    this.aimY = new Float32Array(grains)
    this.depth = new Float32Array(grains)
    // It gathers from a round cloud, so that the canvas never shows its corners.
    for (let i = 0; i < grains; i++) {
      const turn = Math.random() * TAU
      const out = 0.16 * Math.sqrt(-2 * Math.log(1 - Math.random()))
      this.x[i] = 0.5 + out * Math.cos(turn)
      this.y[i] = 0.5 + out * Math.sin(turn)
    }

    let next = 0
    const cover = (share: number, part: number, surface: Surface) => {
      const end = Math.min(grains, next + Math.round(share * grains))
      // The largest patch, so that grains can be spread evenly over the surface.
      let largest = 0
      for (let i = 0; i < 400; i++) {
        largest = Math.max(largest, Math.hypot(...across(surface, Math.random(), Math.random())))
      }
      while (next < end) {
        const u = Math.random()
        const v = Math.random()
        const normal = across(surface, u, v)
        const size = Math.hypot(...normal)
        if (size < 1e-9 || Math.random() * largest > size) continue
        const at = surface(u, v)
        const middle: Point =
          part === PHONES
            ? surface === band
              ? [at[0] * 0.94, 0.48 + (at[1] - 0.48) * 0.94, 0]
              : [Math.sign(at[0]) * EAR[0], EAR[1], 0]
            : [0, part === HEAD ? 0.46 : at[1], 0]
        const outward =
          normal[0] * (at[0] - middle[0]) +
          normal[1] * (at[1] - middle[1]) +
          normal[2] * (at[2] - middle[2])
        this.part[next] = part
        this.place.set(at, next * 3)
        this.facing.set(
          normal.map((n) => (n / size) * (outward < 0 ? -1 : 1)),
          next * 3
        )
        this.fromEar[next] = Math.hypot(Math.abs(at[0]) - EAR[0], at[1] - EAR[1], at[2])
        next++
      }
    }
    cover(0.36, BODY, body)
    cover(0.05, NECK, neck)
    cover(0.34, HEAD, head)
    cover(0.055, PHONES, cup(-1))
    cover(0.055, PHONES, cup(1))
    cover(0.05, PHONES, band)
    // For sound, the place is which ear, the angle, and which arc.
    for (; next < grains; next++) {
      this.part[next] = SOUND
      this.place.set(
        [next % 2 ? 1 : -1, (Math.random() - 0.5) * 1.5, Math.floor(Math.random() * ARCS)],
        next * 3
      )
      this.fromEar[next] = (Math.random() - 0.5) * 0.02
    }
  }

  /** The beat as it lands, 0 to 1, for other sand to move with. */
  pulse = () => this.hit

  /** Some of the grains that can be seen, in shares of the canvas. */
  sample(count: number) {
    const seen: number[] = []
    for (let i = 0; i < this.count; i++) {
      if (this.shown![i] && this.part[i] !== SOUND) seen.push(i)
    }
    return Array.from({ length: seen.length ? count : 0 }, () => {
      const i = seen[Math.floor(Math.random() * seen.length)]
      return { x: this.x[i], y: this.y[i] }
    })
  }

  /** Where to look, in half plates from the middle. */
  look(x: number, y: number) {
    this.towards = { x: Math.max(-1.6, Math.min(1.6, x)), y: Math.max(-1.2, Math.min(1.2, y)) }
    if (this.resting) this.wake()
  }

  /** It recognises something: the head comes up and rings go out from the headphones. */
  cheer() {
    if (this.still) return
    this.glad = 0
    this.wake()
  }

  protected build() {
    this.wake()
  }

  protected busy() {
    return !this.resting || this.glad < 2
  }

  protected settle() {
    this.since = 1000
    this.keen = this.bpm && !this.resting ? 1 : 0
    this.open = this.resting ? 0 : 1
    this.pose(1)
  }

  protected step(time: number) {
    const ease = 1 - Math.exp(-0.03 * time)
    const awake = !this.resting
    this.since += time
    this.pace += ((this.bpm ?? NO_BEAT) - this.pace) * ease
    this.keen += ((this.bpm && awake ? 1 : 0) - this.keen) * ease
    this.open += ((awake ? 1 : 0) - this.open) * ease
    const ahead = (time / 3600) * this.pace
    this.beat += ahead
    const heard = awake ? (this.follow?.() ?? null) : null
    if (heard !== null) {
      // The head should be at its lowest on the beat. It catches up, but never runs backwards.
      const off = heard + DOWN + (TRAIL * this.pace) / 60 - this.beat
      this.beat += Math.max(-0.7 * ahead, (off - Math.round(off)) * (1 - Math.exp(-0.12 * time)))
    }
    this.clock += time / 60
    this.glad += time / 60
    this.pose(time)
  }

  /** One frame of the person. */
  private pose(time: number) {
    const { part, place, facing, fromEar, chance, x, y, still } = this
    const shown = this.shown!
    const { width, height } = this.canvas
    const wide = width / height
    const unit = Math.min(1, wide / SPREAD) * UNIT
    const centreX = 0.5
    const base = 1 - FOOT * unit
    const across = unit / wide

    const idleX = 0.35 * Math.sin(this.clock * 0.41) + 0.2 * Math.sin(this.clock * 0.93 + 1)
    const idleY = 0.18 * Math.sin(this.clock * 0.57 + 2)
    const ease = still ? 1 : 1 - Math.exp(-0.09 * time)
    const roam = this.open
    this.yaw += ((this.towards.x + (still ? 0.45 : idleX * roam)) * 0.42 - this.yaw) * ease
    this.pitch += ((this.towards.y + (still ? 0 : idleY * roam)) * 0.3 - this.pitch) * ease

    // Down quickly on the beat, then slowly up.
    const within = still ? 1 : this.beat % 1
    this.hit = (within < DOWN ? within / DOWN : (1 - (within - DOWN) / (1 - DOWN)) ** 2) * this.keen
    // Much further, and the chin would go through the chest.
    const strength = Math.min(1.5, sandStrength())
    const nod = this.hit * strength
    const { glad } = this
    const up = Math.min(1, glad / 0.16) * Math.max(0, Math.min(1, (1.7 - glad) / 0.8))
    const calm = 1 - 0.75 * up
    const tilt = still
      ? 0
      : 0.13 * Math.sin(this.beat * Math.PI) * (0.4 * roam + 0.6 * this.keen) * calm * strength
    const pitch = this.pitch - 0.05 * this.keen + 0.42 * nod * calm - 0.4 * up
    const drop = -0.095 * nod * calm + 0.075 * up

    const turn = (share: number) => {
      const [sy, cy] = [Math.sin(this.yaw * share), Math.cos(this.yaw * share)]
      const [sp, cp] = [Math.sin(pitch * share), Math.cos(pitch * share)]
      const [sr, cr] = [Math.sin(tilt * share), Math.cos(tilt * share)]
      // Tilt, then nod, then turn.
      return [
        cy * cr + sy * sp * sr,
        -cy * sr + sy * sp * cr,
        sy * cp,
        cp * sr,
        cp * cr,
        -sp,
        -sy * cr + cy * sp * sr,
        sy * sr + cy * sp * cr,
        cy * cp,
      ]
    }
    const turns = [turn(0.16), turn(0.55), turn(1), turn(1)]

    // What is in front, on a coarse grid, so that the chin hides the neck.
    const cell = Math.max(4, Math.round(Math.min(width, height) * 0.02))
    const columns = Math.ceil(width / cell) + 1
    const rows = Math.ceil(height / cell) + 1
    if (this.near.length !== columns * rows) this.near = new Float32Array(columns * rows)
    this.near.fill(-9)

    const { aimX, aimY, depth } = this
    const gather = Math.min(1, this.since / 70)
    for (let i = 0; i < this.count; i++) {
      const kind = part[i]
      const j = i * 3
      if (kind === SOUND) {
        const along = (this.beat + place[j + 2]) / ARCS
        // Sound comes in on the beat; a find sends the same arcs out again.
        const out = glad * 0.95 - place[j + 2] * 0.2
        const cheering = glad < 1.5
        const progress = cheering ? Math.min(1, Math.max(0, out)) : along - Math.floor(along)
        const radius = (cheering ? 0.16 + 0.6 * progress : 0.66 - 0.46 * progress) + fromEar[i]
        const m = turns[HEAD]
        const ex = place[j] * EAR[0]
        const ey = EAR[1] - PIVOT
        aimX[i] =
          centreX + (m[0] * ex + m[1] * ey + place[j] * radius * Math.cos(place[j + 1])) * across
        aimY[i] =
          base - (m[3] * ex + m[4] * ey + PIVOT + drop + radius * Math.sin(place[j + 1])) * unit
        // Fades in far out, and thins towards the arc's ends.
        const strength = Math.sin(Math.min(1, progress * 1.25) * Math.PI) * Math.cos(place[j + 1])
        const loud = cheering ? 1.4 : (0.25 + 0.6 * this.keen) * this.open
        shown[i] = chance[i] < strength * loud * gather ? 1 : 0
        depth[i] = 9
        continue
      }
      const m = turns[kind]
      const ring = this.beat % 1
      const wave =
        still || kind === PHONES
          ? 0
          : Math.exp(-(((fromEar[i] - ring * 1.15) / 0.05) ** 2)) *
              (1 - ring) *
              this.keen *
              strength +
            (glad < 1 ? Math.exp(-(((fromEar[i] - glad * 1.5) / 0.09) ** 2)) * (1 - glad) : 0)
      const px = place[j] + facing[j] * wave * 0.03
      const py = place[j + 1] + facing[j + 1] * wave * 0.03 - PIVOT
      const pz = place[j + 2] + facing[j + 2] * wave * 0.03
      const z = m[6] * px + m[7] * py + m[8] * pz
      const scale = 3.4 / (3.4 - z)
      aimX[i] = centreX + (m[0] * px + m[1] * py + m[2] * pz) * scale * across
      const lift = kind === BODY ? drop * 0.55 : drop
      aimY[i] = base - ((m[3] * px + m[4] * py + m[5] * pz + PIVOT) * scale + lift) * unit
      depth[i] = z

      const nz = m[6] * facing[j] + m[7] * facing[j + 1] + m[8] * facing[j + 2]
      if (nz < -0.02) {
        shown[i] = 0
        continue
      }
      const nx = m[0] * facing[j] + m[1] * facing[j + 1] + m[2] * facing[j + 2]
      const ny = m[3] * facing[j] + m[4] * facing[j + 1] + m[5] * facing[j + 2]
      const edge = (1 - Math.max(0, nz)) ** 2
      const side = Math.max(0, 0.75 * nx - 0.35 * ny)
      const shade =
        kind === PHONES
          ? 1 - 0.75 * Math.max(0, -0.4 * nx + 0.55 * ny + 0.6 * nz) ** 5
          : (kind === HEAD ? 0.1 : 0.06) +
            0.85 * edge +
            (kind === HEAD ? 0.55 : 0.3) * side * side +
            0.7 * wave
      // The shoulders thin out downwards, into whatever sand lies behind.
      const fade = Math.min(1, Math.max(0, (place[j + 1] + 0.68) / 0.36))
      shown[i] = chance[i] < shade * fade ? 1 : 0
      const at =
        Math.max(0, Math.min(rows - 1, ((aimY[i] * height) / cell) | 0)) * columns +
        Math.max(0, Math.min(columns - 1, ((aimX[i] * width) / cell) | 0))
      if (z > this.near[at]) this.near[at] = z
    }

    const finger = this.pointer
    const pull = gather * gather
    for (let i = 0; i < this.count; i++) {
      if (part[i] !== SOUND && shown[i]) {
        const at =
          Math.max(0, Math.min(rows - 1, ((aimY[i] * height) / cell) | 0)) * columns +
          Math.max(0, Math.min(columns - 1, ((aimX[i] * width) / cell) | 0))
        if (depth[i] < this.near[at] - 0.15) shown[i] = 0
      }
      if (still || (part[i] === SOUND && gather === 1)) {
        x[i] = aimX[i]
        y[i] = aimY[i]
        continue
      }
      // Every grain follows at its own pace, which is what makes it look like sand.
      const follow = 1 - Math.exp(-(0.12 + 0.3 * chance[i]) * pull * time)
      x[i] += (aimX[i] - x[i]) * follow + (Math.random() - 0.5) * 0.0011
      y[i] += (aimY[i] - y[i]) * follow + (Math.random() - 0.5) * 0.0011
      if (finger) {
        const dx = (x[i] - finger.x) * Math.max(1, wide)
        const dy = (y[i] - finger.y) * Math.max(1, 1 / wide)
        const gap = Math.hypot(dx, dy) + 0.001
        if (gap < 0.1) {
          const shove = ((0.1 - gap) / gap) * 0.3 * finger.force * time
          x[i] += (dx * shove) / Math.max(1, wide)
          y[i] += (dy * shove) / Math.max(1, 1 / wide)
        }
      }
    }
    // Shoulders and sound run off the plate rather than pile up at its edge.
    for (let i = 0; i < this.count; i++) {
      if (x[i] < 0 || x[i] > 1 || y[i] < 0 || y[i] > 1) shown[i] = 0
    }
  }
}
