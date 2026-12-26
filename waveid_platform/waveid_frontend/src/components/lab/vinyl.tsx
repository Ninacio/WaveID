export function Vinyl({ color, spinning }: { color: string; spinning: boolean }) {
  return (
    <div
      className="spin-record h-full w-full rounded-full"
      style={{
        animationPlayState: spinning ? "running" : "paused",
        background: `radial-gradient(circle, #f2f4fc 0 2.5%, ${color} 3% 17%, transparent 17.5%),
          conic-gradient(from 20deg, transparent 0 8%, rgb(255 255 255 / 0.16) 12%, transparent 18% 50%, rgb(255 255 255 / 0.16) 62%, transparent 70%),
          repeating-radial-gradient(circle, #1a1a2e 0 1.5px, #26263d 2px 3px)`,
      }}
    />
  )
}
