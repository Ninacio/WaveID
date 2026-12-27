import { useRef, useState } from "react"

import { audioLevel } from "@/lib/audio"
import { KINDS } from "@/lib/audio-files"
import { DESK } from "@/lib/desk-figures"
import { volume } from "@/lib/preferences"
import { PageHeader } from "@/components/common/page-header"
import { Plate, type PlateHandle } from "@/components/lab/plate"
import {
  ChecksStrip,
  KeyStrip,
  LightStrip,
  SandStrip,
  SoundStrip,
} from "@/components/settings/strips"

/** Seconds that a silent beat plays on after the sand's fader was moved, and between beats. */
const BEATS_FOR = 3
const BEAT = 0.55

/** What shakes the plate: the app's own sound as loud as it is heard, or a silent beat. */
function shaker() {
  let from = -Infinity
  let moved = -Infinity
  return {
    beat() {
      const now = performance.now() / 1000
      // A long drag keeps one beat going instead of starting it again and again.
      if (now - moved > BEATS_FOR) from = now
      moved = now
    },
    level: () => {
      const now = performance.now() / 1000
      const left = 1 - (now - moved) / BEATS_FOR
      const hit = left > 0 ? Math.exp((((now - from) % BEAT) / BEAT) * -4) * Math.sqrt(left) : 0
      return Math.max(0.8 * hit, (audioLevel() * volume.get()) / 100)
    },
  }
}

export function SettingsPage() {
  const [touched, setTouched] = useState<keyof typeof DESK>("rest")
  // Like a weak match: sand that won't settle.
  const [refused, setRefused] = useState(false)
  const [shake] = useState(shaker)
  const plate = useRef<PlateHandle>(null)

  const touch = (control: keyof typeof DESK) => () => {
    setTouched(control)
    setRefused(false)
  }

  return (
    <div className="space-y-8">
      <PageHeader title="Settings" />

      <div className="overflow-hidden rounded-xl bg-border">
        <Plate
          handle={plate}
          figure={DESK[touched]}
          grains={12000}
          agitation={refused ? 0.85 : 0}
          level={shake.level}
          playing
          className="h-40 sm:h-52"
        />
        {/* The gaps show the colour behind them as lines between the strips. */}
        <div className="grid grid-cols-2 gap-px pt-px md:grid-cols-6 lg:grid-cols-[1fr_1fr_1fr_1fr_1.35fr]">
          <div className="grid md:col-span-2 lg:col-span-1">
            <SoundStrip onTouch={touch("sound")} onNote={() => plate.current?.wake()} />
          </div>
          <div className="grid md:col-span-2 lg:col-span-1">
            <SandStrip
              onTouch={touch("sand")}
              onMove={() => {
                shake.beat()
                plate.current?.wake()
              }}
            />
          </div>
          <div className="grid md:col-span-2 lg:col-span-1">
            <LightStrip onTouch={touch("light")} />
          </div>
          <div className="grid md:col-span-3 lg:col-span-1">
            <ChecksStrip onTouch={touch("checks")} onClear={() => plate.current?.scatter()} />
          </div>
          <div className="col-span-2 grid md:col-span-3 lg:col-span-1">
            <KeyStrip
              onTouch={touch("key")}
              onAnswer={(accepted) => {
                setRefused(!accepted)
                if (accepted) setTouched("rest")
                plate.current?.scatter()
              }}
            />
          </div>
        </div>
      </div>

      <p className="text-sm text-muted-foreground">
        Uploads can be {KINDS} files of up to 150 MB and 60 minutes. For developers, there are{" "}
        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          className="font-medium text-foreground underline underline-offset-4 hover:no-underline"
        >
          API docs
        </a>
        .
      </p>
    </div>
  )
}
