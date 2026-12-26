import { ROWS, type Picture } from "@/lib/bench"
import { drawPrint, type Figure } from "@/lib/chladni"

/** Shapes for the page's sand (`lib/page-sand.ts`), drawn in its two inks. */

export const SHAPE = "#ffffff"
export const ACCENT = "#ff0000"

/** Where something sits in the element that holds the shape, whatever moves it for now. */
export function within(element: HTMLElement, place: HTMLElement) {
  let x = 0
  let y = 0
  let at: HTMLElement | null = element
  while (at && at !== place) {
    x += at.offsetLeft
    y += at.offsetTop
    at = at.offsetParent as HTMLElement | null
  }
  return { x, y, width: element.offsetWidth, height: element.offsetHeight }
}

const figures = new Map<string, HTMLCanvasElement>()

/** A Chladni figure on a round plate, thinning out towards the rim. */
export function figureImage(figure: Figure, ink: string, size: number): HTMLCanvasElement {
  const key = `${JSON.stringify(figure)} ${ink} ${size}`
  const old = figures.get(key)
  if (old) return old
  const canvas = document.createElement("canvas")
  figures.set(key, canvas)
  drawPrint(canvas, figure, ink, size)
  const context = canvas.getContext("2d")
  if (!context) return canvas
  const half = size / 2
  const rim = context.createRadialGradient(half, half, half * 0.78, half, half, half)
  rim.addColorStop(0, "#000")
  rim.addColorStop(1, "transparent")
  context.globalCompositeOperation = "destination-in"
  context.fillStyle = rim
  context.fillRect(0, 0, size, size)
  return canvas
}

/** Pictures hold still, so each has to be turned into an image only once per ink. */
const images = new WeakMap<Picture, Map<string, HTMLCanvasElement>>()

/** A spectrogram, low notes at the bottom: the louder, the more sand. */
export function pictureImage(picture: Picture, ink: string): HTMLCanvasElement {
  const made = images.get(picture) ?? new Map<string, HTMLCanvasElement>()
  images.set(picture, made)
  const old = made.get(ink)
  if (old) return old
  const canvas = document.createElement("canvas")
  canvas.width = picture.columns
  canvas.height = ROWS
  const context = canvas.getContext("2d")
  if (context) {
    const image = context.createImageData(picture.columns, ROWS)
    const green = ink === ACCENT ? 0 : 255
    for (let c = 0; c < picture.columns; c++) {
      for (let r = 0; r < ROWS; r++) {
        const shade = picture.shade[c * ROWS + r]
        image.data.set(
          [255, green, green, 255 * shade ** 2.2],
          ((ROWS - 1 - r) * picture.columns + c) * 4
        )
      }
    }
    context.putImageData(image, 0, 0)
  }
  made.set(ink, canvas)
  return canvas
}
