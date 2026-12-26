import path from "path"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

// https://vite.dev/config/
const BACKEND_URL = process.env.VITE_BACKEND_URL ?? "http://localhost:8000"

// Backend (FastAPI) routes proxied in dev so the SPA can call them same-origin.
const apiRoutes = [
  "/health",
  "/query",
  "/identify",
  "/catalogue",
  "/ingest-track",
  "/reset-catalogue",
  "/auth",
]

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  build: {
    // FastAPI serves the app from here (see waveid_backend/middleware/frontend.py).
    outDir: path.resolve(__dirname, "../waveid_backend/static"),
    emptyOutDir: true,
    // The server's security policy blocks fonts embedded in the CSS.
    assetsInlineLimit: (file) => (file.endsWith(".woff2") ? false : undefined),
  },
  server: {
    proxy: Object.fromEntries(
      apiRoutes.map((route) => [
        route,
        {
          target: BACKEND_URL,
          changeOrigin: true,
          // SPA routes like /query and /catalogue share paths with the API.
          // Browser page loads (Accept: text/html) fall through to the SPA;
          // fetch/XHR calls (Accept: application/json, */*) hit the backend.
          bypass: (req: { method?: string; headers: { accept?: string } }) =>
            req.method === "GET" &&
            req.headers.accept?.includes("text/html")
              ? "/index.html"
              : undefined,
        },
      ])
    ),
  },
})
