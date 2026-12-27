import { lazy, Suspense, useEffect, useLayoutEffect } from "react"
import { Navigate, Route, Routes, useLocation, useNavigationType } from "react-router-dom"

import { AppShell } from "@/components/layout/app-shell"

/** Each page is loaded when it is first opened. */
const PAGES = {
  landing: () => import("@/pages/landing"),
  dashboard: () => import("@/pages/dashboard"),
  query: () => import("@/pages/query"),
  catalogue: () => import("@/pages/catalogue"),
  track: () => import("@/pages/track-detail"),
  settings: () => import("@/pages/settings"),
  sets: () => import("@/pages/sets"),
}

const LandingPage = lazy(() => PAGES.landing().then((page) => ({ default: page.LandingPage })))
const DashboardPage = lazy(() =>
  PAGES.dashboard().then((page) => ({ default: page.DashboardPage }))
)
const QueryPage = lazy(() => PAGES.query().then((page) => ({ default: page.QueryPage })))
const CataloguePage = lazy(() =>
  PAGES.catalogue().then((page) => ({ default: page.CataloguePage }))
)
const TrackDetailPage = lazy(() =>
  PAGES.track().then((page) => ({ default: page.TrackDetailPage }))
)
const SettingsPage = lazy(() => PAGES.settings().then((page) => ({ default: page.SettingsPage })))
const SetsPage = lazy(() => PAGES.sets().then((page) => ({ default: page.SetsPage })))

/** Long enough for the page that was opened to have loaded and settled. */
const REST_AFTER_MS = 2500

export default function App() {
  const { pathname } = useLocation()
  const change = useNavigationType()

  // New pages open at the top; Back and Forward return to where you were.
  useLayoutEffect(() => {
    if (change !== "POP") window.scrollTo({ top: 0, behavior: "instant" })
  }, [pathname, change])

  // The others follow, so that they open at once, and still do after the app is updated.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      for (const load of Object.values(PAGES)) load().catch(() => undefined)
    }, REST_AFTER_MS)
    return () => window.clearTimeout(timer)
  }, [])

  return (
    <Suspense>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route element={<AppShell />}>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/query" element={<QueryPage />} />
          <Route path="/catalogue" element={<CataloguePage />} />
          <Route path="/catalogue/:trackId" element={<TrackDetailPage />} />
          <Route path="/sets" element={<SetsPage />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  )
}
