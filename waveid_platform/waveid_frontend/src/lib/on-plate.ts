import type { Ground } from "@/lib/chladni"

/** The colours of a song beside another's. If they share a plate, this one is turned over. */
export function groundBeside(ground: Ground, first: Ground): Ground {
  if (ground.plate !== first.plate) return ground
  return { name: `${ground.name} turned over`, plate: ground.sand, sand: ground.plate }
}

/** Repaints a part of the page to be read on a plate's colour. */
export function onPlate(ground: Ground | null) {
  if (!ground) return undefined
  const { plate, sand } = ground
  return {
    color: sand,
    "--foreground": sand,
    "--muted-foreground": sand,
    "--signal": sand,
    "--accent": sand,
    "--primary": sand,
    "--primary-foreground": plate,
    "--ring": sand,
    "--secondary-foreground": sand,
    "--secondary": `color-mix(in srgb, ${sand} 16%, ${plate})`,
    "--border": `color-mix(in srgb, ${sand} 30%, ${plate})`,
    "--input": `color-mix(in srgb, ${sand} 45%, ${plate})`,
  } as React.CSSProperties
}
