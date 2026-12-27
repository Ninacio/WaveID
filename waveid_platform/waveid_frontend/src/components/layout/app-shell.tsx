import { Suspense, useState } from "react"
import { Link, NavLink, Outlet, useLocation } from "react-router-dom"
import { motion } from "framer-motion"
import { AudioWaveform, Disc3, Library, Settings2 } from "lucide-react"

import { isTravelling } from "@/lib/open-song"
import { cn } from "@/lib/utils"
import { Logo } from "@/components/brand/logo"
import { HealthPill } from "@/components/layout/health-pill"
import { MutedNote } from "@/components/layout/muted-note"
import { ThemeToggle } from "@/components/theme/theme-toggle"

const NAV = [
  { to: "/dashboard", label: "Crate", icon: Disc3 },
  { to: "/query", label: "Identify", icon: AudioWaveform },
  { to: "/catalogue", label: "Catalogue", icon: Library },
  { to: "/settings", label: "Settings", icon: Settings2 },
]

/** The set checker is reached from Identify, and has no place of its own. */
const isWithin = (to: string, path: string) => to === "/query" && path === "/sets"

/** Markers move sideways only (`layout="x"`), or a scrolled page would make them fly in. */
const slide = { type: "spring", stiffness: 480, damping: 38 } as const

function Page() {
  const [fades] = useState(() => !isTravelling())
  return (
    <div className={cn(fades && "page-in")}>
      <Suspense>
        <Outlet />
      </Suspense>
    </div>
  )
}

export function AppShell() {
  const location = useLocation()

  return (
    <div className="flex min-h-svh flex-col overflow-x-clip">
      <a
        href="#main"
        className="sr-only z-50 rounded-full bg-primary px-4 py-2 text-primary-foreground focus:not-sr-only focus:fixed focus:top-3 focus:left-3"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-30 bg-background/92 backdrop-blur-md">
        <div className="mx-auto flex h-18 max-w-7xl items-center gap-4 px-4 lg:px-8">
          <Link to="/" aria-label="WaveID home" className="rounded-md">
            <Logo />
          </Link>
          <nav aria-label="Main" className="mx-auto hidden rounded-full bg-secondary p-1 md:flex">
            {NAV.map(({ to, label }) => (
              <NavLink
                key={to}
                to={to}
                className={({ isActive }) =>
                  cn(
                    "relative rounded-full px-5 py-2 text-sm font-semibold transition-colors",
                    isActive || isWithin(to, location.pathname)
                      ? "text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground"
                  )
                }
              >
                {({ isActive }) => (
                  <>
                    {(isActive || isWithin(to, location.pathname)) && (
                      <motion.span
                        layoutId="nav"
                        layout="x"
                        transition={slide}
                        className="absolute inset-0 rounded-full bg-primary"
                      />
                    )}
                    <span className="relative">{label}</span>
                  </>
                )}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2 md:ml-0">
            <HealthPill />
            <MutedNote />
            <ThemeToggle />
          </div>
        </div>
      </header>

      <main
        id="main"
        className="mx-auto w-full max-w-7xl flex-1 px-4 pt-6 pb-28 md:pb-16 lg:px-8 lg:pt-8"
      >
        <Page key={location.pathname} />
      </main>

      {/* Phones: the same four places, within reach of a thumb. */}
      <nav
        aria-label="Main"
        className="fixed inset-x-3 bottom-3 z-30 flex rounded-2xl bg-ink p-1.5 text-white shadow-xl shadow-ink/30 md:hidden dark:bg-secondary"
      >
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              cn(
                "relative flex flex-1 flex-col items-center gap-1 rounded-xl py-2 text-xs font-medium transition-colors",
                isActive || isWithin(to, location.pathname) ? "text-ink" : "text-white/75"
              )
            }
          >
            {({ isActive }) => (
              <>
                {(isActive || isWithin(to, location.pathname)) && (
                  <motion.span
                    layoutId="tab"
                    layout="x"
                    transition={slide}
                    className="absolute inset-0 rounded-xl bg-brass"
                  />
                )}
                <Icon className="relative size-5" aria-hidden="true" />
                <span className="relative">{label}</span>
              </>
            )}
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
