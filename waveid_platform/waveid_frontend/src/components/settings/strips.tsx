import { useEffect, useRef, useState, type ReactNode } from "react"
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query"
import { useReducedMotion } from "framer-motion"
import { Eye, EyeOff, Loader2 } from "lucide-react"
import { toast } from "sonner"

import { getApiKey, getHealth, setApiKey, verifyApiKey } from "@/lib/api"
import { drawPrint, HOUSE_FIGURE } from "@/lib/chladni"
import { clearChecks } from "@/lib/clear-checks"
import { count, formatBytes } from "@/lib/format"
import { keepSound, wantsSound } from "@/lib/listen-along"
import { playNote } from "@/lib/note"
import { liveliness, usePreference, volume } from "@/lib/preferences"
import { loadHistory } from "@/lib/query-history"
import { clipBytes, ROOM } from "@/lib/saved-checks"
import { spreadTheme } from "@/lib/spread-theme"
import { Fader, Meter } from "@/components/lab/fader"
import { useTheme, type ThemeChoice } from "@/components/theme/theme-provider"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { cn } from "@/lib/utils"

/** One control of the desk: its name, what is moved, what it is set to, and what that means. */
function Strip({
  title,
  value,
  note,
  onTouch,
  className,
  children,
  below,
}: {
  title: string
  value?: string
  note?: ReactNode
  /** Someone picked it up. */
  onTouch: () => void
  className?: string
  children: ReactNode
  below?: ReactNode
}) {
  return (
    <section
      aria-label={title}
      className={cn("flex min-w-0 flex-col items-start bg-card p-5 lg:p-6", className)}
      onPointerDown={onTouch}
      onFocus={onTouch}
    >
      <h2 className="text-lg font-semibold">{title}</h2>
      <div className="mt-5 flex h-56 w-full items-stretch">{children}</div>
      {value && (
        <p key={value} className="swap-in mt-5 text-xl font-semibold">
          {value}
        </p>
      )}
      {note && <p className="mt-1 text-sm text-muted-foreground">{note}</p>}
      {below}
    </section>
  )
}

export function SoundStrip({ onTouch, onNote }: { onTouch: () => void; onNote: () => void }) {
  const now = usePreference(volume)
  const [along, setAlong] = useState(wantsSound)
  const display = now ? `${now}%` : "Muted"
  return (
    <Strip
      title="Sound"
      value={display}
      note="Everything the app plays."
      onTouch={onTouch}
      below={
        <label className="mt-4 flex cursor-pointer items-center gap-3 text-sm font-medium">
          <input
            type="checkbox"
            role="switch"
            checked={along}
            onChange={() => {
              keepSound(!along)
              setAlong(!along)
            }}
            className="peer sr-only"
          />
          <span
            className="flex h-6 w-10 shrink-0 rounded-full bg-muted-foreground p-0.5 transition-colors peer-checked:bg-primary peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ring *:transition-transform *:duration-200 *:ease-(--ease-spring) peer-checked:*:translate-x-4"
            aria-hidden="true"
          >
            <span className="size-5 rounded-full bg-card shadow-sm shadow-ink/25" />
          </span>
          Play clips while they are checked
        </label>
      }
    >
      <Fader
        label="Volume"
        value={now}
        step={5}
        display={display}
        onChange={(next) => {
          volume.set(next)
          void playNote().then(onNote)
        }}
      />
    </Strip>
  )
}

function mood(value: number) {
  if (value === 0) return "Still"
  if (value < 40) return "Calm"
  if (value <= 60) return "Normal"
  return value < 90 ? "Lively" : "Wild"
}

export function SandStrip({ onTouch, onMove }: { onTouch: () => void; onMove: () => void }) {
  const now = usePreference(liveliness)
  const reduced = useReducedMotion()
  return (
    <Strip
      title="Sand"
      value={mood(now)}
      note={
        reduced
          ? "Your device asks for less motion, so the sand lies still wherever this is."
          : "How far it jumps, on every page. The avatar nods along."
      }
      onTouch={onTouch}
    >
      <Fader
        label="Sand movement"
        value={now}
        step={5}
        display={mood(now)}
        mark={50}
        onChange={(next) => {
          liveliness.set(next)
          onMove()
        }}
      />
    </Strip>
  )
}

const DAY = { plate: "#f2f4fc", sand: "#1f3dff" }
const NIGHT = { plate: "#0f1033", sand: "#ffc629" }

function Half({ look, corner }: { look: typeof DAY; corner?: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (canvas.current) drawPrint(canvas.current, HOUSE_FIGURE, look.sand, 120)
  }, [look])
  return (
    <span
      className="absolute inset-0"
      style={{
        backgroundColor: look.plate,
        clipPath: corner ? "polygon(100% 0, 100% 100%, 0 100%)" : undefined,
      }}
    >
      <canvas ref={canvas} className="absolute inset-[7%] h-[86%] w-[86%]" />
    </span>
  )
}

const LOOKS: { value: ThemeChoice; name: string }[] = [
  { value: "light", name: "Light" },
  { value: "dark", name: "Dark" },
  { value: "system", name: "Match my computer" },
]

export function LightStrip({ onTouch }: { onTouch: () => void }) {
  const { choice, setChoice } = useTheme()
  return (
    <Strip title="Light" onTouch={onTouch}>
      <div role="radiogroup" aria-label="Light or dark" className="flex flex-col justify-between">
        {LOOKS.map(({ value, name }) => (
          <label
            key={value}
            className={cn(
              "flex cursor-pointer items-center gap-3 rounded-md text-sm font-medium transition-colors has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-4 has-[:focus-visible]:outline-ring",
              choice === value ? "text-foreground" : "text-muted-foreground hover:text-foreground"
            )}
          >
            <input
              type="radio"
              name="look"
              checked={choice === value}
              onChange={(event) =>
                void spreadTheme(event.currentTarget.parentElement!, () => setChoice(value))
              }
              className="sr-only"
            />
            <span
              className={cn(
                "relative block size-16 shrink-0 overflow-hidden rounded-[3px] ring-offset-3 ring-offset-card transition-shadow",
                choice === value ? "ring-2 ring-primary" : "ring-1 ring-border"
              )}
              aria-hidden="true"
            >
              <Half look={value === "dark" ? NIGHT : DAY} />
              {value === "system" && <Half look={NIGHT} corner />}
            </span>
            {name}
          </label>
        ))}
      </div>
    </Strip>
  )
}

export function ChecksStrip({ onTouch, onClear }: { onTouch: () => void; onClear: () => void }) {
  const client = useQueryClient()
  const { data } = useQuery({
    queryKey: ["kept-checks"],
    queryFn: async () => {
      const checks = loadHistory()
      const bytes = checks.length ? await clipBytes(checks).catch(() => 0) : 0
      return { checks: checks.length, bytes }
    },
    staleTime: 0,
    networkMode: "always",
  })
  const some = !!data?.checks
  return (
    <Strip
      title="Saved checks"
      value={data && (some ? count(data.checks, "check") : "None")}
      note={
        some
          ? `Clips take up ${formatBytes(data.bytes)} of the 1 GB they may use in this browser.`
          : "What you check is kept in this browser only."
      }
      onTouch={onTouch}
      below={
        some && (
          <Button
            variant="secondary"
            size="sm"
            className="mt-4"
            onClick={() => {
              onClear()
              clearChecks(() => void client.invalidateQueries({ queryKey: ["kept-checks"] }))
            }}
          >
            Clear checks
          </Button>
        )
      }
    >
      <span className="relative block w-20">
        {/* Anything at all lights the lowest bar. */}
        <Meter share={some ? Math.max(0.001, Math.min(1, data.bytes / ROOM)) : 0} />
      </span>
    </Strip>
  )
}

export function KeyStrip({
  onTouch,
  onAnswer,
  className,
}: {
  onTouch: () => void
  /** Whether the server took the key. */
  onAnswer: (accepted: boolean) => void
  className?: string
}) {
  const [key, setKey] = useState(getApiKey)
  const [reveal, setReveal] = useState(false)
  const [shakes, setShakes] = useState(false)
  const [refused, setRefused] = useState(false)
  const health = useQuery({ queryKey: ["health"], queryFn: getHealth, retry: false })

  const save = useMutation({
    mutationFn: verifyApiKey,
    onSuccess: (accepted, tried) => {
      onAnswer(accepted)
      setRefused(!accepted)
      if (accepted) {
        setApiKey(tried)
        toast.success("The server took the key. It's saved.")
      } else setShakes(true)
    },
    onError: (error: Error) => toast.error(`The key isn't saved. ${error.message}`),
  })

  if (health.data?.key_needed === false) {
    return (
      <Strip title="Server key" onTouch={onTouch} className={className}>
        <div className="space-y-3">
          <p className="text-xl font-semibold">Not needed</p>
          <p className="max-w-[44ch] text-sm text-muted-foreground">
            Your server lets anyone who can open this page edit and delete songs. If others can
            reach it, set <span className="font-medium text-foreground">WAVEID_API_KEY</span> on the
            server. This is then where the key goes.
          </p>
        </div>
      </Strip>
    )
  }

  return (
    <Strip title="Server key" onTouch={onTouch} className={className}>
      <form
        className="w-full max-w-md space-y-3"
        onSubmit={(event) => {
          event.preventDefault()
          if (save.isPending) return
          const typed = key.trim()
          if (typed) return save.mutate(typed)
          setApiKey("")
          setRefused(false)
          toast.success("Key removed.")
        }}
      >
        <p id="key-note" className="text-sm text-muted-foreground">
          Your server asks for it before songs are edited or deleted. It is saved in this browser
          only.
        </p>
        <div className={cn("relative", shakes && "shake")} onAnimationEnd={() => setShakes(false)}>
          <Input
            type={reveal ? "text" : "password"}
            autoComplete="off"
            value={key}
            onChange={(event) => {
              setKey(event.target.value)
              setRefused(false)
              onTouch()
            }}
            aria-label="Server key"
            aria-describedby="key-note"
            aria-invalid={refused}
            className="pr-11"
          />
          <button
            type="button"
            onClick={() => setReveal((shown) => !shown)}
            className="absolute top-1/2 right-1.5 -translate-y-1/2 rounded-full p-1.5 text-muted-foreground hover:text-foreground"
            aria-label={reveal ? "Hide key" : "Show key"}
          >
            {reveal ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
          </button>
        </div>
        <p role="status" className="text-sm font-medium text-destructive empty:hidden">
          {refused && "The server doesn't take this key, so it isn't saved."}
        </p>
        <Button type="submit">
          {save.isPending && <Loader2 className="animate-spin" />}
          Save key
        </Button>
      </form>
    </Strip>
  )
}
