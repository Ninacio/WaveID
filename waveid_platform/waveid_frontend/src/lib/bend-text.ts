/** How a clip was changed, in words. */

export const speedText = (speed: number) => {
  const percent = Math.round((speed - 1) * 100)
  return percent === 0 ? "Unchanged" : `${Math.abs(percent)}% ${percent > 0 ? "faster" : "slower"}`
}

export const shiftText = (shift: number) =>
  shift === 0
    ? "Unchanged"
    : `${Math.abs(shift)} ${Math.abs(shift) === 1 ? "semitone" : "semitones"} ${shift > 0 ? "up" : "down"}`

/** "12% faster and 3 semitones up", or nothing if neither changed. */
export function changesText(speed: number, shift: number): string {
  return [speedText(speed), shiftText(shift)].filter((text) => text !== "Unchanged").join(" and ")
}
