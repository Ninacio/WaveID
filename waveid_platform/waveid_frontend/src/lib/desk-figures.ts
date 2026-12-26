import { HOUSE_FIGURE, type Figure } from "@/lib/chladni"

/** The figure the sand takes for each control of the desk, simple enough to tell apart. */
export const DESK: Record<"rest" | "sound" | "sand" | "light" | "checks" | "key", Figure> = {
  rest: HOUSE_FIGURE,
  sound: {
    modes: [
      [1, 4, 1],
      [2, 5, 1],
    ],
    mix: 0.3,
  },
  sand: {
    modes: [
      [3, 4, -1],
      [1, 6, 1],
    ],
    mix: 0.4,
  },
  light: {
    modes: [
      [2, 4, 1],
      [4, 6, 1],
    ],
    mix: 0.5,
  },
  checks: {
    modes: [
      [2, 7, -1],
      [3, 5, 1],
    ],
    mix: 0.35,
  },
  key: {
    modes: [
      [1, 3, -1],
      [3, 6, -1],
    ],
    mix: 0.4,
  },
}
