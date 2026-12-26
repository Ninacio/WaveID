# WaveID Frontend

Modern web client for the WaveID audio identification platform, built with
Vite + React + TypeScript, Tailwind CSS v4, and shadcn-style components.

## Stack

- **Vite + React 19 + TypeScript** - app foundation
- **Tailwind CSS v4** (`@tailwindcss/vite`) - styling; the design is described in
  `design-system/waveid/MASTER.md`
- **shadcn/ui conventions** - primitives in `src/components/ui`
- **React Router** - routing
- **TanStack Query** - data fetching/caching against the FastAPI backend
- **framer-motion** - springs, sliding markers and the home page headline
- **wavesurfer.js** - waveform players
- **sonner** - toast notifications

## Getting started

```bash
cd waveid_platform/waveid_frontend
npm install
npm run dev        # http://localhost:5173
```

The dev server proxies backend routes (`/health`, `/query`, `/catalogue`,
`/ingest-track`, `/reset-catalogue`, `/auth`) to the FastAPI backend. Start the
backend separately:

```bash
cd waveid_platform
uvicorn waveid_backend.main:app --reload --port 8000
```

Override the backend target with `VITE_BACKEND_URL` if it runs elsewhere.

## Build

```bash
npm run build      # type-check + production build to ../waveid_backend/static/
npm run preview    # preview the production build
```

FastAPI serves the build at `http://localhost:8000`. The output is not committed,
so run the build after cloning or changing the frontend, and restart the backend
after the first build.

## Structure

```
src/
  components/
    brand/      WaveID logo + wave mark
    catalogue/  Adding and editing songs
    common/     Reusable pieces (dropzone, page header, empty state, ...)
    lab/        Sand plates, record crate, sliders and faders
    landing/    Home page sections
    layout/     App shell (top bar, phone tab bar, health pill)
    query/      Verdict, side-by-side player, songs in a mix, match slip
    settings/   Strips of the mixing desk
    ui/         shadcn primitives
  lib/          API client (api.ts), sand engines and listener, tempo, audio, home page matcher
  pages/        Landing, Dashboard, Query, Catalogue, Track detail, Settings
  workers/      Runs the home page matcher off the main thread
```

## Configuration

| Env var            | Default                 | Purpose                              |
| ------------------ | ----------------------- | ------------------------------------ |
| `VITE_BACKEND_URL` | `http://localhost:8000` | Dev proxy target for backend routes  |
| `VITE_API_BASE`    | `""` (same-origin)      | Production API base URL for fetches  |
