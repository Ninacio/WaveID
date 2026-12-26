/** Chladni figures: the still lines on a vibrating plate, where sand gathers.
 * Each track gets its own, picked from its ID, so it looks the same everywhere. */

type Mode = [n: number, m: number, sign: 1 | -1]

export interface Figure {
  modes: [Mode, Mode]
  /** How much of the second mode is mixed in. */
  mix: number
}

export interface Ground {
  name: string
  plate: string
  sand: string
}

export const GROUNDS: Ground[] = [
  { name: "brass", plate: "#ffc629", sand: "#15143a" },
  { name: "cobalt", plate: "#1f3dff", sand: "#ffffff" },
  { name: "vermilion", plate: "#ff5733", sand: "#2b0b3d" },
  { name: "mint", plate: "#8be3bf", sand: "#0b3a52" },
  { name: "pink", plate: "#ffa3cb", sand: "#4a0d5c" },
  { name: "sky", plate: "#a4d0ff", sand: "#1a2bb0" },
  { name: "forest", plate: "#0d6b50", sand: "#ffd7e6" },
  { name: "plum", plate: "#54206b", sand: "#ffb98f" },
]

export const BRASS = GROUNDS[0]
export const COBALT = GROUNDS[1]

/** The plate on the home page and in the logo. */
export const HOUSE_FIGURE: Figure = {
  modes: [
    [3, 5, -1],
    [1, 7, -1],
  ],
  mix: 0.35,
}

function hash(text: string): number {
  let h = 0x811c9dc5
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193)
  return h >>> 0
}

function random(seed: number) {
  let a = seed
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function figureFor(id: string): Figure {
  const next = random(hash(id))
  const mode = (max: number): Mode => {
    const n = 1 + Math.floor(next() * (max - 2))
    const m = n + 1 + Math.floor(next() * (max - n))
    return [n, m, next() < 0.5 ? 1 : -1]
  }
  return { modes: [mode(6), mode(8)], mix: 0.2 + next() * 0.45 }
}

export function groundFor(id: string): Ground {
  return GROUNDS[hash(`${id}:ground`) % GROUNDS.length]
}

export interface Field {
  columns: number
  rows: number
  /** Height of the plate's movement; zero along the figure's lines. */
  value: Float32Array
  /** The step from each point to the nearest line. */
  stepX: Float32Array
  stepY: Float32Array
}

/** Samples a figure over a plate `aspect` times as wide as it is tall. */
export function buildField(figure: Figure, aspect: number, resolution: number): Field {
  const spanX = Math.max(1, aspect)
  const spanY = Math.max(1, 1 / aspect)
  const columns = Math.round(resolution * spanX)
  const rows = Math.round(resolution * spanY)
  const value = new Float32Array(columns * rows)
  const stepX = new Float32Array(columns * rows)
  const stepY = new Float32Array(columns * rows)
  const waves = (length: number, span: number, n: number) => {
    const cos = new Float32Array(length)
    const sin = new Float32Array(length)
    for (let i = 0; i < length; i++) {
      const u = (0.5 + ((i + 0.5) / length - 0.5) * span) * Math.PI * n
      cos[i] = Math.cos(u)
      sin[i] = -Math.sin(u) * Math.PI * n
    }
    return { cos, sin }
  }
  figure.modes.forEach(([n, m, sign], index) => {
    const weight = index === 0 ? 1 : figure.mix
    const xn = waves(columns, spanX, n)
    const xm = waves(columns, spanX, m)
    const yn = waves(rows, spanY, n)
    const ym = waves(rows, spanY, m)
    for (let r = 0, i = 0; r < rows; r++) {
      for (let c = 0; c < columns; c++, i++) {
        value[i] += weight * (xn.cos[c] * ym.cos[r] + sign * xm.cos[c] * yn.cos[r])
        stepX[i] += weight * (xn.sin[c] * ym.cos[r] + sign * xm.sin[c] * yn.cos[r])
        stepY[i] += weight * (xn.cos[c] * ym.sin[r] + sign * xm.cos[c] * yn.sin[r])
      }
    }
  })
  for (let i = 0; i < value.length; i++) {
    const steep = stepX[i] * stepX[i] + stepY[i] * stepY[i] + 6
    // In shares of the plate's own width and height.
    stepX[i] *= -value[i] / steep / spanX
    stepY[i] *= -value[i] / steep / spanY
  }
  return { columns, rows, value, stepX, stepY }
}

function channels(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16)
  return [n >> 16, (n >> 8) & 255, n & 255]
}

/** Draws a still figure as solid lines on a canvas `aspect` times as wide as it is tall. */
export function drawPrint(
  canvas: HTMLCanvasElement,
  figure: Figure,
  sand: string,
  size: number,
  aspect = 1
) {
  const { value, columns, rows } = buildField(figure, aspect, size)
  canvas.width = columns
  canvas.height = rows
  const context = canvas.getContext("2d")
  if (!context) return
  const image = context.createImageData(columns, rows)
  const [r, g, b] = channels(sand)
  const edge = Math.min(0.3, 9 / size)
  for (let i = 0; i < value.length; i++) {
    const line = Math.min(1, Math.max(0, (0.2 + edge - Math.abs(value[i])) / edge))
    image.data.set([r, g, b, line * 255], i * 4)
  }
  context.putImageData(image, 0, 0)
}
