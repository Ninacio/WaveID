import { buildField, HOUSE_FIGURE, type Figure } from "@/lib/chladni"
import { sandStrength } from "@/lib/preferences"
import { Sand } from "@/lib/sand"

/** A head and shoulders in headphones, made of sand. It nods to a beat and looks at the
 * pointer. The shells of its headphones show the figure of what it hears, and how it holds
 * itself says what it makes of it. */

type Point = [x: number, y: number, z: number]
type Surface = (u: number, v: number) => Point

const BODY = 0
const NECK = 1
const HEAD = 2
const BAND = 3
/** The sound going into the headphones. */
const SOUND = 4
/** The cups, from here on: the left one as you see it, then the right one. */
const PAD = 5
const SHELL = 7
const FACE = 9
/** The arm that comes up to the right cup, with a mitten for a hand, and its thumb. */
const ARM = 11
const THUMB = 12

const EAR: Point = [0.335, 0.45, 0]
/** The seam of a cup, between the cushion on the ear and the shell outside. */
const CUP: Point = [0.345, 0.44, 0.02]
/** How far the outside is turned to the front, so that more of its figure can be seen. */
const CUP_TURN = 0.46
/** Half of a cup: how far the shell bulges out, how wide it is and how tall. */
const DOME: Point = [0.125, 0.17, 0.205]
/** The cushion: how far in from the rim its middle runs, and half its width and depth. */
const CUSHION = { at: 0.76, wide: 0.25, deep: 0.045 }
/** How far a cup slips down its ear. */
const SLIP: Point = [0.045, -0.17, 0.05]
/** The share of the shell that a figure takes up. */
const PLATE = 0.95
/** It leans in to listen: how far the head comes forward from the shoulders, and how far it is
 * bowed. */
const JUT: Point = [0, -0.1, 0.26]
const BOW = 0.16
/** The headband: thickly padded, just clear of the head. */
const HOOP = { wide: 0.36, tall: 0.425, thick: 0.13, deep: 0.1 }
/** What the head turns about. */
const PIVOT = 0.12
/** The size of the figure, as a share of its plate's shorter side. */
export const UNIT = 0.57
/** How much wider than its plate the canvas is, so that sound has room on both sides. */
export const SPREAD = 1.36
/** How far below the neck the plate ends, in the figure's own size. */
export const FOOT = 0.6
const TAU = Math.PI * 2
/** Beats a sound takes to reach the ear. */
const ARCS = 3
/** Sways this slowly without a beat to follow. */
const NO_BEAT = 34
/** To the music it turns from side to side, so that each cup gets its turn to be seen, and tilts
 * its head: how far, and how many beats there and back take. */
const TURNS = { far: 0.75, beats: 8 }
const TILTS = { far: 0.2, beats: 4 }
/** Above this many beats per minute the turns get smaller, so that they don't get faster. */
const BRISK = 105
/** It never turns further than this, wherever it looks. */
const FURTHEST = 0.95
/** Without music it stays half turned, so that one cup can be seen. */
const REST = -0.75
/** The share of a beat it takes the head to go down. */
const DOWN = 0.14
/** Seconds the sand trails behind the head. */
const TRAIL = 0.06
/** How quickly it takes up another posture, and how little it swings past it. */
const STIFF = 9
const DAMPING = 0.72

/** The arm, as round and plain as the rest of it: one soft tube from inside the shoulder to the
 * tips of a mitten. Where it leaves the body, how long it is above and below the elbow, and
 * which way the elbow points once the hand is up. */
const SHOULDER: Point = [0.42, -0.36, 0]
const UPPER = 0.46
const LOWER = 0.56
const ELBOW: Point = [1, -1.6, 0.2]
/** Half as thick at each of the points it runs through, from the shoulder to the tips. */
const THICK = [0.14, 0.15, 0.135, 0.105, 0.092, 0.088, 0.08]
/** The mitten holds the cup from behind and below, so that its figure can still be seen: the
 * angle around the cup, how far off its middle (1 is the rim), and how far out from the seam. */
type Bend = [turn: number, off: number, out: number]
const MITTEN: Bend[] = [
  [-34, 1.9, -0.05],
  [-10, 1.52, -0.01],
  [18, 1.4, 0.01],
  [48, 1.22, 0.035],
]
const HOLD: { through: [Bend, Bend, Bend]; thick: number } = {
  through: [
    [-52, 1.4, 0],
    [-84, 1.4, 0.05],
    [-116, 1.16, 0.075],
  ],
  thick: 0.052,
}
/** How far below its cup the hand starts, and how far the shoulder comes up with it. */
const REACH = 1.05
const SHRUG = 0.05
/** The arm sets off gently and settles softly: it follows a pull that builds up over so many
 * seconds. How quickly it follows, and how little it swings past. */
const PULL = 0.6
const EAGER = 10
const SETTLED = 0.82
/** Points along the arm that are worked out for every frame. */
const JOINTS = 40

/** What it makes of the sound: still listening, sure of the song, in two minds, or nothing
 * it knows. */
export type Mood = "listening" | "sure" | "unsure" | "nothing"

const POSTURES = {
  listening: { proud: 0, lean: 0, off: 0 },
  sure: { proud: 1, lean: 0, off: 0 },
  unsure: { proud: 0, lean: 1, off: 0 },
  nothing: { proud: 0, lean: 0, off: 1 },
}
type Posture = (typeof POSTURES)["listening"]

/** From 0 to 1 and no further, gently at both ends. */
const smooth = (t: number) => {
  const x = Math.min(1, Math.max(0, t))
  return x * x * (3 - 2 * x)
}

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
  [-0.12, 0.255],
  [-0.19, 0.365],
  [-0.26, 0.465],
  [-0.34, 0.545],
  [-0.46, 0.6],
  [-0.62, 0.62],
  [-0.9, 0.61],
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
  0.24 - 0.26 * u + JUT[1] * (1 - u),
  0.132 * Math.sin(v * TAU) + JUT[2] * (1 - u),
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
/** The cups are measured from the middle of the seam: outwards, across and up. */
const dome = (a: number, b: number): Point => [
  DOME[0] * Math.sqrt(Math.max(0, 1 - a * a - b * b)),
  DOME[1] * a,
  DOME[2] * b,
]
/** Which way the shell faces there. */
const domeFacing = ([out, across, up]: Point): Point => {
  const n = [out / DOME[0] ** 2, across / DOME[1] ** 2, up / DOME[2] ** 2]
  const size = Math.hypot(...n)
  return [n[0] / size, n[1] / size, n[2] / size]
}
const shell: Surface = (u, v) => {
  const out = Math.sin((u * Math.PI) / 2)
  return dome(out * Math.cos(v * TAU), out * Math.sin(v * TAU))
}
const cushion: Surface = (u, v) => {
  const out = CUSHION.at + CUSHION.wide * Math.cos(v * TAU)
  return [
    CUSHION.deep * (Math.sin(v * TAU) - 1),
    DOME[1] * out * Math.cos(u * TAU),
    DOME[2] * out * Math.sin(u * TAU),
  ]
}
/** The middle of the cushion nearest to a point on it. */
const cushionMiddle = ([, across, up]: Point): Point => {
  const turn = Math.atan2(up / DOME[2], across / DOME[1])
  return [
    -CUSHION.deep,
    DOME[1] * CUSHION.at * Math.cos(turn),
    DOME[2] * CUSHION.at * Math.sin(turn),
  ]
}
/** The middle of the band, from one end to the other. */
const hoop = (along: number, out = 1): Point => [
  HOOP.wide * out * Math.cos(along),
  0.48 + HOOP.tall * out * Math.sin(along),
  0,
]
const band: Surface = (u, v) => {
  // Padded at the crown, slim where it meets the cups.
  const pad = 0.42 + 0.58 * Math.sin(u * Math.PI) ** 1.5
  const [x, y] = hoop(u * Math.PI, 1 + HOOP.thick * pad * Math.cos(v * TAU))
  return [x, y, HOOP.deep * pad * Math.sin(v * TAU)]
}

/** Where a point of the mitten is, measured like the cup. */
const aroundCup = ([turn, off, out]: Bend): Point => {
  const angle = (turn * Math.PI) / 180
  return [out, DOME[1] * off * Math.cos(angle), DOME[2] * off * Math.sin(angle)]
}
const mitten = MITTEN.map(aroundCup)
const [thumbFrom, thumbVia, thumbTo] = HOLD.through.map(aroundCup)
/** From where the thumb holds on to where it lies beside the fingers. */
const tucked = add(mitten[1], thumbVia, -1)
const thumbMiddle = (u: number) =>
  add(
    add(add([0, 0, 0], thumbFrom, (1 - u) ** 2), thumbVia, 2 * u * (1 - u)),
    thumbTo,
    u * u
  )
const thumb: Surface = (u, v) => {
  const way = unitOf(add(thumbMiddle(u + 0.01), thumbMiddle(u - 0.01), -1))
  const side = unitOf([0, -way[2], way[1]])
  const over = crossed(way, side)
  const round = HOLD.thick * Math.sqrt(Math.max(0, 1 - Math.max(0, (u - 0.65) / 0.35) ** 2))
  return add(
    add(thumbMiddle(u), side, round * Math.cos(v * TAU)),
    over,
    round * Math.sin(v * TAU)
  )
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

/** What stands where: how it is turned, row by row, and where its middle is. */
type Frame = { m: number[]; at: Point }

function times(a: number[], b: number[]) {
  const row = (r: number, c: number) => a[r] * b[c] + a[r + 1] * b[c + 3] + a[r + 2] * b[c + 6]
  return [0, 3, 6].flatMap((r) => [row(r, 0), row(r, 1), row(r, 2)])
}

function move(m: number[], [x, y, z]: Point): Point {
  return [
    m[0] * x + m[1] * y + m[2] * z,
    m[3] * x + m[4] * y + m[5] * z,
    m[6] * x + m[7] * y + m[8] * z,
  ]
}

function add(a: Point, b: Point, share = 1): Point {
  return [a[0] + b[0] * share, a[1] + b[1] * share, a[2] + b[2] * share]
}

function dot(a: Point, b: Point) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

function unitOf(a: Point): Point {
  const size = Math.hypot(...a) || 1
  return [a[0] / size, a[1] / size, a[2] / size]
}

function crossed(a: Point, b: Point): Point {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/** Where the elbow has to be for the arm to reach from the shoulder to the wrist, bent towards
 * `pole`. */
function elbowOf(shoulder: Point, wrist: Point, pole: Point): Point {
  const gap = add(wrist, shoulder, -1)
  const way = unitOf(gap)
  const far = Math.min(UPPER + LOWER - 0.001, Math.max(LOWER - UPPER + 0.02, Math.hypot(...gap)))
  const along = (UPPER ** 2 - LOWER ** 2 + far ** 2) / (2 * far)
  const out = unitOf(add(pole, way, -dot(pole, way)))
  return add(add(shoulder, way, along), out, Math.sqrt(Math.max(0, UPPER ** 2 - along ** 2)))
}

/** A soft line through all of `points`, at `t` from 0 to 1. */
function through(points: number[][], t: number): number[] {
  const at = Math.min(points.length - 1.0001, Math.max(0, t * (points.length - 1)))
  const i = Math.floor(at)
  const f = at - i
  const [b, c] = [points[i], points[i + 1]]
  const [a, d] = [points[i - 1] ?? b, points[i + 2] ?? c]
  return b.map(
    (_, k) =>
      b[k] +
      0.5 *
        f *
        (c[k] - a[k] + f * (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k] + f * (3 * (b[k] - c[k]) + d[k] - a[k])))
  )
}

export class Listener extends Sand {
  /** Beats per minute; null for none. */
  bpm: number | null = null
  /** How far through a beat the sound playing is, 0 to 1; null if that isn't known. */
  follow: (() => number | null) | null = null
  /** Nothing left to listen to: it stops moving, but still looks at the pointer. */
  resting = false
  mood: Mood = "listening"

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
  /** The same beats, but never hurried or held up to land on the music. */
  private even = 0
  private clock = 0
  /** Sixtieths of a second since the sand began to gather. */
  private since = 0
  /** Seconds since it last recognised something. */
  private glad = 100
  /** Seconds since it last heard something it might know. */
  private doubt = 100
  /** Seconds since it noticed a second song. */
  private second = 100
  private posture: Posture = { ...POSTURES.listening }
  private swing: Posture = { ...POSTURES.listening }
  /** The figure on each cup, as text. */
  private cups = ["", ""]
  /** How strongly the beat lands right now, 0 to 1. */
  private hit = 0
  /** How much sound is arriving, 0 to 1. */
  private open = 0
  private near = new Float32Array(0)
  /** The same for the arm alone, which lies in front of whatever it passes. */
  private over = new Float32Array(0)
  /** How far the arm has come up, 0 to 1 and a little past, and how fast it is moving. */
  private raised = 0
  private raising = 0
  private pull = 0
  /** The middle of the arm at evenly spaced joints, how thick it is there, and which way is
   * along it. */
  private limb = new Float32Array(JOINTS * 7)
  /** Where each grain is heading, and how far forward. */
  private aimX: Float32Array
  private aimY: Float32Array
  private depth: Float32Array

  /** With `arm`, it can lift a hand to its headphones, which takes some more sand. */
  constructor(canvas: HTMLCanvasElement, most: number, still: boolean, arm = false) {
    const grains = arm ? Math.round(1.2 * most) : most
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
    const cover = (share: number, part: number, surface: Surface, inside?: Surface) => {
      const end = Math.min(grains, next + Math.round(share * most))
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
        const middle: Point = inside
          ? inside(u, v)
          : part === BAND
            ? hoop(Math.atan2((at[1] - 0.48) / HOOP.tall, at[0] / HOOP.wide))
            : part >= SHELL
              ? [0, 0, 0]
              : part >= PAD
                ? cushionMiddle(at)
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
        if (part < PAD) {
          this.fromEar[next] = Math.hypot(Math.abs(at[0]) - EAR[0], at[1] - EAR[1], at[2])
        }
        next++
      }
    }
    cover(0.2, BODY, body)
    cover(0.05, NECK, neck)
    cover(0.27, HEAD, head)
    cover(0.115, BAND, band)
    for (const side of [0, 1]) {
      cover(0.06, PAD + side, cushion)
      cover(0.02, SHELL + side, shell)
      const seam = Math.min(most, next + Math.round(0.014 * most))
      for (; next < seam; next++) {
        const turn = Math.random() * TAU
        this.part[next] = SHELL + side
        this.place.set(dome(Math.cos(turn), Math.sin(turn)), next * 3)
        this.facing.set([0.2, 0.98 * Math.cos(turn), 0.98 * Math.sin(turn)], next * 3)
      }
      // The figure says where on the shell these lie.
      const end = Math.min(most, next + Math.round(0.054 * most))
      for (; next < end; next++) this.part[next] = FACE + side
    }
    this.sprinkle([HOUSE_FIGURE, HOUSE_FIGURE])
    // For sound, the place is which ear, the angle, and which arc.
    for (; next < most; next++) {
      this.part[next] = SOUND
      this.place.set(
        [next % 2 ? 1 : -1, (Math.random() - 0.5) * 1.5, Math.floor(Math.random() * ARCS)],
        next * 3
      )
      this.fromEar[next] = (Math.random() - 0.5) * 0.02
    }
    if (!arm) return
    cover(0.025, THUMB, thumb, thumbMiddle)
    // For the arm, the place is how far along it is and at which angle around it.
    for (; next < grains; next++) {
      this.part[next] = ARM
      // The hand gets more of them than the sleeve.
      this.place.set([Math.random() ** 0.8, Math.random() * TAU, 0], next * 3)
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
    this.towards = { x: Math.max(-1.1, Math.min(1.1, x)), y: Math.max(-1.2, Math.min(1.2, y)) }
    if (this.resting) this.wake()
  }

  /** It hears something. A song it is sure of brings the head up, and sends rings out from the
   * headphones; for one that only might be there, it presses a cup to its ear, twice. */
  react() {
    if (this.still) return
    if (this.mood === "sure") this.glad = 0
    else if (this.mood === "unsure") this.doubt = 0
    this.wake()
  }

  /** Another song comes through under the one it knows: it starts, turns that cup to the front and
   * presses it to its ear. The other song's sound then rings out from there. */
  notice() {
    if (this.still) return
    this.second = 0
    this.wake()
  }

  /** The figures on its headphones: another one on the right if it hears two songs at once. */
  showOnCups(left: Figure, right = left) {
    this.sprinkle([left, right])
    this.wake()
  }

  /** Lays the sand of the cups out. It doesn't start to move: whoever made this may want to
   * drive it. */
  private sprinkle(figures: Figure[]) {
    const { part, place, facing, count } = this
    for (const [side, figure] of figures.entries()) {
      const shape = JSON.stringify(figure)
      if (this.cups[side] === shape) continue
      this.cups[side] = shape
      const { value, columns } = buildField(figure, 1, 96)
      for (let i = 0; i < count; i++) {
        if (part[i] !== FACE + side) continue
        let across = 0
        let up = 0
        for (let tries = 0; tries < 60; tries++) {
          const out = Math.sqrt(Math.random())
          const turn = Math.random() * TAU
          across = out * Math.cos(turn)
          up = out * Math.sin(turn)
          const column = Math.min(columns - 1, ((0.5 + across / 2) * columns) | 0)
          const row = Math.min(columns - 1, ((0.5 - up / 2) * columns) | 0)
          // As wide as the lines on a sleeve.
          if (Math.random() < (0.3 - Math.abs(value[row * columns + column])) / 0.1) break
        }
        const at = dome(across * PLATE, up * PLATE)
        place.set(at, i * 3)
        facing.set(domeFacing(at), i * 3)
      }
    }
  }

  protected build() {
    this.wake()
  }

  protected busy() {
    return !this.resting || this.open > 0.01 || this.glad < 2 || this.doubt < 2 || this.second < 3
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
    this.even += ahead
    const heard = awake ? (this.follow?.() ?? null) : null
    if (heard !== null) {
      // The head should be at its lowest on the beat. It catches up, but never runs backwards.
      const off = heard + DOWN + (TRAIL * this.pace) / 60 - this.beat
      this.beat += Math.max(-0.7 * ahead, (off - Math.round(off)) * (1 - Math.exp(-0.12 * time)))
    }
    this.clock += time / 60
    this.glad += time / 60
    this.doubt += time / 60
    this.second += time / 60
    this.pose(time)
  }

  /** Swings into the posture for its mood. */
  private stand(time: number) {
    const { posture, swing, still } = this
    const wanted = POSTURES[this.mood]
    const seconds = Math.min(0.05, time / 60)
    for (const key of ["proud", "lean", "off"] as const) {
      if (still) {
        posture[key] = wanted[key]
        continue
      }
      const pull = STIFF * STIFF * (wanted[key] - posture[key]) - 2 * DAMPING * STIFF * swing[key]
      swing[key] += pull * seconds
      posture[key] += swing[key] * seconds
    }
    return posture
  }

  /** Where the cups are. The right one slips down off its ear, or is pressed closer. */
  private cupFrame(side: number, turn: number[], jut: Point, off: number, press: number): Frame {
    const right = side > 0
    const slip = right ? off : 0
    const close = right ? press : 0
    const angle = CUP_TURN + 0.12 * slip
    const [s, c] = [Math.sin(angle), Math.cos(angle)]
    // The tops lean in, as cups do that are clamped to a head.
    const roll = 0.1 * side - 0.45 * slip
    const [sr, cr] = [Math.sin(roll), Math.cos(roll)]
    // Outwards, across and up, each as a column.
    const own = [side * c, s, 0, 0, 0, 1, s, -side * c, 0]
    const rolled = [cr, -sr, 0, sr, cr, 0, 0, 0, 1]
    const at: Point = [
      side * (CUP[0] + SLIP[0] * slip - 0.04 * close),
      CUP[1] - PIVOT + SLIP[1] * slip + 0.01 * close,
      CUP[2] + SLIP[2] * slip - 0.012 * close,
    ]
    return { m: times(turn, times(rolled, own)), at: add(move(turn, at), jut) }
  }

  /** Brings the arm up for as long as a cup is pressed to an ear, and down again. */
  private reachFor(ears: number, lean: number, time: number) {
    const wanted = lean > 0.3 || ears > 0.05 ? 1 : 0
    if (this.still) return (this.raised = this.mood === "unsure" ? 1 : 0)
    const seconds = Math.min(0.05, time / 60)
    const step = seconds / PULL
    this.pull = Math.min(1, Math.max(0, this.pull + (wanted ? step : -step)))
    this.raising +=
      (EAGER * EAGER * (smooth(this.pull) - this.raised) - 2 * SETTLED * EAGER * this.raising) * seconds
    this.raised = Math.max(0, this.raised + this.raising * seconds)
    if (!this.pull && this.raised < 0.004) this.raised = this.raising = 0
    return this.raised
  }

  /** Lays out the arm: from the shoulder, which comes up a little, over the elbow to a hand on
   * its way to the cup. */
  private bend(cup: Frame, lift: number, shoulder: Point) {
    const swing = Math.sin(Math.min(1, lift) * Math.PI)
    // It passes in front of the chest, as a hand does.
    const away: Point = [0.14 * swing, -REACH * (1 - lift), 0.22 * swing]
    // Hanging down, it is no more than the side of the body.
    const full = 0.4 + 0.6 * smooth(lift / 0.35)
    const hold = add(cup.at, away)
    const [wrist, ...rest] = mitten.map((at) => add(move(cup.m, at), hold))
    const pole = add([0.5, 0, -1], add(ELBOW, [0.5, 0, -1], -1), smooth(lift * 1.3))
    const elbow = elbowOf(shoulder, wrist, pole)
    const points = [add(shoulder, [-0.12, -0.02, -0.02]), shoulder, elbow, wrist, ...rest].map((at, k) => [
      ...at,
      THICK[k] * full,
    ])
    // Evenly spaced, so that its sand is too.
    const fine = Array.from({ length: 97 }, (_, k) => through(points, k / 96))
    const run = [0]
    for (let k = 1; k < fine.length; k++) {
      const [a, b] = [fine[k - 1], fine[k]]
      run.push(run[k - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]))
    }
    const { limb } = this
    for (let n = 0, k = 1; n < JOINTS; n++) {
      const wanted = (run[96] * n) / (JOINTS - 1)
      while (k < 96 && run[k] < wanted) k++
      const [a, b] = [fine[k - 1], fine[k]]
      const share = Math.min(1, (wanted - run[k - 1]) / (run[k] - run[k - 1] || 1))
      const way = unitOf([b[0] - a[0], b[1] - a[1], b[2] - a[2]])
      limb.set([...a.map((from, i) => from + (b[i] - from) * share), ...way], n * 7)
    }
    return { m: cup.m, at: hold, long: run[96] }
  }

  /** Whether a point lies inside the arm. */
  private inArm(px: number, py: number, pz: number, until = JOINTS) {
    const { limb } = this
    for (let k = 0; k < until * 7; k += 7) {
      const [dx, dy, dz] = [px - limb[k], py - limb[k + 1], pz - limb[k + 2]]
      if (dx * dx + dy * dy + dz * dz < limb[k + 3] * limb[k + 3] * 0.94) return true
    }
    return false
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
    this.yaw += ((this.towards.x + (still ? 0 : idleX * roam)) * 0.34 - this.yaw) * ease
    this.pitch += ((this.towards.y + (still ? 0 : idleY * roam)) * 0.3 - this.pitch) * ease

    // Down quickly on the beat, then slowly up.
    const within = still ? 1 : this.beat % 1
    this.hit = (within < DOWN ? within / DOWN : (1 - (within - DOWN) / (1 - DOWN)) ** 2) * this.keen
    // Much further, and the chin would go through the chest.
    const strength = Math.min(1.5, sandStrength())
    const { glad, doubt, second } = this
    const { proud, lean, off } = this.stand(time)
    const nod = Math.min(1.6, this.hit * strength * (1 + 0.45 * proud - 0.45 * lean - 0.3 * off))
    const bump = (from: number, since = doubt) =>
      since > from && since < from + 0.5 ? Math.sin(((since - from) / 0.5) * Math.PI) ** 2 : 0
    // Taken aback at first, then all ears.
    const start = second < 0.3 ? Math.sin((second / 0.3) * Math.PI) : 0
    const ears = smooth((second - 0.15) / 0.35) * (1 - smooth((second - 2) / 0.7))
    const lift = this.reachFor(ears, lean, time)
    const press =
      0.35 * lean + 0.9 * bump(0.35) + 0.9 * bump(0.95) + ears * (0.55 + 0.6 * bump(0.9, second))
    const up = Math.min(1, glad / 0.16) * Math.max(0, Math.min(1, (1.7 - glad) / 0.8))
    const calm = (1 - 0.75 * up) * (1 - 0.8 * ears)
    // There and back, waiting a little at either end.
    const swing = ({ far, beats }: typeof TURNS) =>
      still
        ? 0
        : far *
          Math.min(1, BRISK / this.pace) *
          Math.sin(1.25 * Math.sin((this.even / beats) * TAU))
    const lively = (0.45 * roam + 0.55 * this.keen) * calm * (1 - 0.6 * lean) * (1 - 0.75 * off)
    const sway = swing(TILTS) * lively * strength
    const towards = this.yaw + swing(TURNS) * lively + REST * (still ? 1 : 1 - roam) + 0.3 * start
    const yaw = FURTHEST * Math.tanh((towards + (REST - towards) * Math.max(ears, 0.8 * lift)) / FURTHEST)
    const tilt = sway - 0.24 * lean - 0.03 * press + 0.06 * off - 0.2 * ears
    const pitch =
      BOW + this.pitch - 0.05 * this.keen + 0.42 * nod * calm - 0.4 * up - 0.12 * proud + 0.09 * off + 0.1 * ears - 0.16 * start
    const drop = -0.095 * nod * calm + 0.075 * up + 0.025 * proud - 0.03 * off

    const turn = (share: number) => {
      const [sy, cy] = [Math.sin(yaw * share), Math.cos(yaw * share)]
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
    const whole = turn(1)
    const from = (m: number[]): Frame => ({ m, at: move(m, [0, -PIVOT, 0]) })
    const jut = move(turn(0.35), JUT)
    const cups = [-1, 1].map((side) => this.cupFrame(side, whole, jut, off, press))
    const upright = { m: whole, at: add(move(whole, [0, -PIVOT, 0]), jut) }
    const frames = [
      from(turn(0.16)),
      from(turn(0.55)),
      upright,
      upright,
      upright,
      ...cups,
      ...cups,
      ...cups,
    ]
    // What the cups hide, on the screen: the outline of a whole egg, and how far forward it is.
    const eggs = cups.map(({ m, at }) => {
      const scale = 3.4 / (3.4 - at[2])
      const spread = (r: number, c: number) =>
        DOME.reduce((sum, half, k) => sum + m[r + k] * m[c + k] * half * half, 0)
      const [xx, xy, yy] = [spread(0, 0), spread(0, 3), spread(3, 3)]
      const [xz, yz, zz] = [spread(0, 6), spread(3, 6), spread(6, 6)]
      const size = xx * yy - xy * xy
      const forX = (xz * yy - yz * xy) / size
      const forY = (yz * xx - xz * xy) / size
      return {
        x: centreX + at[0] * scale * across,
        y: base - ((at[1] + PIVOT) * scale + drop) * unit,
        scale,
        xx: yy / size,
        xy: -xy / size,
        yy: xx / size,
        z: at[2],
        forX,
        forY,
        bulge: Math.sqrt(Math.max(0, zz - xz * forX - yz * forY)),
      }
    })

    // A plain loop: this runs for most grains of every frame.
    const behindCup = (sx: number, sy: number, z: number) => {
      for (let side = 0; side < 2; side++) {
        const egg = eggs[side]
        const dx = (sx - egg.x) / across / egg.scale
        if (dx > 0.25 || dx < -0.25) continue
        const dy = (egg.y - sy) / unit / egg.scale
        const out = egg.xx * dx * dx + 2 * egg.xy * dx * dy + egg.yy * dy * dy
        if (out >= 1) continue
        if (z < egg.z + egg.forX * dx + egg.forY * dy + egg.bulge * Math.sqrt(1 - out)) return true
      }
      return false
    }

    // What is in front, on a coarse grid, so that the chin hides the neck.
    const cell = Math.max(4, Math.round(Math.min(width, height) * 0.02))
    const columns = Math.ceil(width / cell) + 1
    const rows = Math.ceil(height / cell) + 1
    if (this.near.length !== columns * rows) this.near = new Float32Array(columns * rows)
    this.near.fill(-9)
    if (this.over.length !== this.near.length) this.over = new Float32Array(this.near.length)
    this.over.fill(-9)

    const loose = 0.6 * this.hit * (1 - proud) + 0.2 * lean + 0.35 * off
    const jitter = still ? 0 : 0.035 * Math.max(0, loose) * strength
    const { aimX, aimY, depth } = this
    const chest = frames[BODY]
    const shrug = SHRUG * Math.min(1, lift)
    const hold = lift > 0 ? this.bend(cups[1], lift, add(SHOULDER, [0, shrug, 0])) : null
    const gather = Math.min(1, this.since / 70)
    const cellOf = (i: number) =>
      Math.max(0, Math.min(rows - 1, ((aimY[i] * height) / cell) | 0)) * columns +
      Math.max(0, Math.min(columns - 1, ((aimX[i] * width) / cell) | 0))
    for (let i = 0; i < this.count; i++) {
      const kind = part[i]
      const j = i * 3
      if (kind >= ARM) break
      if (kind === SOUND) {
        const along = (this.beat + place[j + 2]) / ARCS
        // Sound comes in on the beat; a find sends the same arcs out again.
        const rung = place[j] > 0 && second < 2.4 ? Math.min(glad, second - 0.8) : glad
        const out = rung * 0.95 - place[j + 2] * 0.2
        const cheering = rung < 1.5
        const progress = cheering ? Math.min(1, Math.max(0, out)) : along - Math.floor(along)
        const radius = (cheering ? 0.24 + 0.52 * progress : 0.64 - 0.38 * progress) + fromEar[i]
        const ear = cups[place[j] < 0 ? 0 : 1].at
        aimX[i] = centreX + (ear[0] + place[j] * radius * Math.cos(place[j + 1])) * across
        aimY[i] = base - (ear[1] + PIVOT + drop + radius * Math.sin(place[j + 1])) * unit
        // Fades in far out, and thins towards the arc's ends.
        const strength = Math.sin(Math.min(1, progress * 1.25) * Math.PI) * Math.cos(place[j + 1])
        const loud = cheering ? 1.4 : (0.25 + 0.6 * this.keen) * this.open
        shown[i] = chance[i] < strength * loud * gather ? 1 : 0
        depth[i] = 9
        continue
      }
      const { m, at: middle } = frames[kind]
      const ring = this.beat % 1
      const wave =
        still || kind >= BAND
          ? 0
          : Math.exp(-(((fromEar[i] - ring * 1.15) / 0.05) ** 2)) *
              (1 - ring) *
              this.keen *
              strength +
            (glad < 1 ? Math.exp(-(((fromEar[i] - glad * 1.5) / 0.09) ** 2)) * (1 - glad) : 0)
      // The band gives, so that the cup that slips stays on it.
      const give =
        kind === BAND && place[j] > 0
          ? off * Math.max(0, Math.min(1, place[j] / HOOP.wide)) ** 3
          : 0
      const px = place[j] + facing[j] * wave * 0.03 + SLIP[0] * give
      const py = place[j + 1] + facing[j + 1] * wave * 0.03 + SLIP[1] * give
      const pz = place[j + 2] + facing[j + 2] * wave * 0.03
      const z = middle[2] + m[6] * px + m[7] * py + m[8] * pz
      const scale = 3.4 / (3.4 - z)
      const wx = middle[0] + m[0] * px + m[1] * py + m[2] * pz
      let wy = middle[1] + m[3] * px + m[4] * py + m[5] * pz
      if (kind === BODY && shrug) wy += shrug * smooth((px - 0.1) / 0.35)
      aimX[i] = centreX + wx * scale * across
      const fall = kind === BODY ? drop * 0.55 : drop
      aimY[i] = base - ((wy + PIVOT) * scale + fall) * unit
      depth[i] = z
      // The arm and the shoulder are one shape.
      if (hold && kind === BODY && px > 0.3 && this.inArm(wx, wy, z, JOINTS / 2)) {
        shown[i] = 0
        continue
      }

      const nz = m[6] * facing[j] + m[7] * facing[j + 1] + m[8] * facing[j + 2]
      if (nz < -0.02) {
        shown[i] = 0
        continue
      }
      if (kind < PAD && behindCup(aimX[i], aimY[i], z)) {
        shown[i] = 0
        continue
      }
      if (kind < SHELL && kind >= PAD && m[6] > 0.02) {
        // The shell hides the cushion behind it.
        const ahead = -px / m[6]
        const a = (py + ahead * m[7]) / DOME[1]
        const b = (pz + ahead * m[8]) / DOME[2]
        if (a * a + b * b < 0.98) {
          shown[i] = 0
          continue
        }
      }
      if (kind >= FACE) {
        // Sand on a plate: it jumps on the beat, and lies still once the song is certain.
        aimX[i] += (Math.random() - 0.5) * jitter * across
        aimY[i] += (Math.random() - 0.5) * jitter * unit
        // Seen edge on, its grains would run together.
        shown[i] = chance[i] < nz * 1.6 ? 1 : 0
        continue
      }
      const nx = m[0] * facing[j] + m[1] * facing[j + 1] + m[2] * facing[j + 2]
      const ny = m[3] * facing[j] + m[4] * facing[j + 1] + m[5] * facing[j + 2]
      const edge = (1 - Math.max(0, nz)) ** 2
      const side = Math.max(0, 0.75 * nx - 0.35 * ny)
      const shade =
        kind >= SHELL
          ? 0.05 + 1.1 * (1 - Math.max(0, nz)) ** 2.5
          : kind >= PAD
            ? 0.95 - 0.5 * Math.max(0, 0.5 * ny + 0.85 * nz) ** 6
            : kind >= BAND
              ? 1 - 0.75 * Math.max(0, -0.4 * nx + 0.55 * ny + 0.6 * nz) ** 5
              : (kind === HEAD ? 0.1 : 0.06) +
                0.85 * edge +
                (kind === HEAD ? 0.55 : 0.3) * side * side +
                0.7 * wave
      // The shoulders thin out downwards, into whatever sand lies behind.
      const fade = kind === BODY ? Math.min(1, Math.max(0, (place[j + 1] + 0.6) / 0.34)) : 1
      shown[i] = chance[i] < shade * fade ? 1 : 0
      const at = cellOf(i)
      if (z > this.near[at]) this.near[at] = z
    }

    if (hold) {
      const { limb } = this
      const { m: own, at: mid } = chest
      const grip = smooth((lift - 0.6) / 0.4)
      for (let i = this.count - 1; part[i] >= ARM; i--) {
        const j = i * 3
        let at: Point
        let to: Point
        let along = 1
        if (part[i] === THUMB) {
          // Beside the fingers until the hand closes on the cup.
          const own: Point = [place[j], place[j + 1], place[j + 2]]
          at = add(move(hold.m, add(own, tucked, 1 - grip)), hold.at)
          to = move(hold.m, [facing[j], facing[j + 1], facing[j + 2]])
          if (this.inArm(at[0], at[1], at[2])) {
            shown[i] = 0
            continue
          }
        } else {
          along = place[j]
          const spot = along * (JOINTS - 1)
          const k = Math.min(JOINTS - 2, spot | 0) * 7
          const f = spot - k / 7
          const of = (n: number) => limb[k + n] + (limb[k + 7 + n] - limb[k + n]) * f
          const way = unitOf([of(4), of(5), of(6)])
          const side = unitOf([way[1], -way[0], 0])
          const front = crossed(side, way)
          // The tips are as round as a ball.
          const thick = of(3)
          const tip = Math.max(0, 1 - ((1 - along) * hold.long) / thick)
          const round = Math.sqrt(1 - tip * tip)
          const turn = place[j + 1]
          to = add(
            add(add([0, 0, 0], side, round * Math.cos(turn)), front, round * Math.sin(turn)),
            way,
            tip
          )
          at = add([of(0), of(1), of(2)], to, thick)
          // What lies inside the body doesn't show, so that the two are one shape.
          if (along < 0.6) {
            const [dx, dy, dz] = [at[0] - mid[0], at[1] - mid[1] - shrug, at[2] - mid[2]]
            const bx = own[0] * dx + own[3] * dy + own[6] * dz
            const by = own[1] * dx + own[4] * dy + own[7] * dz
            const bz = own[2] * dx + own[5] * dy + own[8] * dz
            if (by < 0.02 && (bx / curve(WIDTH, by)) ** 2 + (bz / curve(DEPTH, by)) ** 2 < 0.97) {
              shown[i] = 0
              continue
            }
          }
        }
        const scale = 3.4 / (3.4 - at[2])
        const fall = drop * (0.55 + 0.45 * smooth(along * 1.6))
        aimX[i] = centreX + at[0] * scale * across
        aimY[i] = base - ((at[1] + PIVOT) * scale + fall) * unit
        depth[i] = at[2]
        if (to[2] < -0.02 || behindCup(aimX[i], aimY[i], at[2])) {
          shown[i] = 0
          continue
        }
        // Shaded like the head, and fading out below like the shoulders.
        const side = Math.max(0, 0.75 * to[0] - 0.35 * to[1])
        const shade = 0.1 + 1.25 * (1 - to[2]) ** 2 + 0.4 * side * side
        const fade = Math.min(1, Math.max(0, (at[1] + PIVOT + 0.6) / 0.2))
        shown[i] = chance[i] < shade * fade ? 1 : 0
        const cellNow = cellOf(i)
        if (at[2] > this.over[cellNow]) this.over[cellNow] = at[2]
      }
    } else {
      // Its sand waits below the plate.
      for (let i = this.count - 1; part[i] >= ARM; i--) {
        shown[i] = 0
        x[i] = aimX[i] = centreX + 0.6 * across
        y[i] = aimY[i] = 1.02
      }
    }

    const finger = this.pointer
    const pull = gather * gather
    for (let i = 0; i < this.count; i++) {
      if (shown[i]) {
        const at = cellOf(i)
        const arm = this.over[at]
        // Sound stops at the arm, wherever that is.
        if (part[i] === SOUND ? arm > -9 : depth[i] < this.near[at] - 0.15) shown[i] = 0
        else if (depth[i] < arm - (part[i] < ARM ? 0.04 : 0.13)) shown[i] = 0
      }
      if (still || (part[i] === SOUND && gather === 1)) {
        x[i] = aimX[i]
        y[i] = aimY[i]
        continue
      }
      // Every grain follows at its own pace, which is what makes it look like sand.
      // The cups keep up better, so that their figures stay clear in a turn.
      const least = part[i] >= ARM ? 0.35 : part[i] >= PAD ? 0.2 : 0.12
      const follow = 1 - Math.exp(-(least + 0.3 * chance[i]) * pull * time)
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
