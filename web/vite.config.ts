import { createReadStream, existsSync, statSync } from 'node:fs'
import { join, normalize, resolve } from 'node:path'
import react from '@vitejs/plugin-react'
import type { Plugin } from 'vite'
import { defineConfig } from 'vitest/config'

const MIME: Record<string, string> = {
  '.wav': 'audio/wav',
  '.json': 'application/json',
  '.jsonl': 'application/x-ndjson',
}

/**
 * Dev-mode fixture loader (task 10.7): serves the repo's real trial bundles
 * (../artifacts/live-trial-5, ../artifacts/live-pert-combined, ...) at
 * /artifacts/* so the trial drill-down demos without the full stack.
 * See web/README.md "Artifacts fixture mode".
 */
function artifactsFixtureServer(): Plugin {
  const root = resolve(__dirname, '..', 'artifacts')
  return {
    name: 'artifacts-fixture-server',
    configureServer(server) {
      server.middlewares.use('/artifacts', (req, res, next) => {
        const url = (req.url ?? '/').split('?')[0]
        const path = normalize(join(root, decodeURIComponent(url)))
        if (!path.startsWith(root) || !existsSync(path) || !statSync(path).isFile()) {
          next()
          return
        }
        const ext = path.slice(path.lastIndexOf('.'))
        res.setHeader('Content-Type', MIME[ext] ?? 'application/octet-stream')
        res.setHeader('Access-Control-Allow-Origin', '*')
        createReadStream(path).pipe(res)
      })
    },
  }
}

export default defineConfig({
  plugins: [react(), artifactsFixtureServer()],
  server: {
    proxy: {
      // Everything the SPA calls under /api goes to the FastAPI service.
      '/api': {
        target: process.env.VITE_API_TARGET ?? 'http://localhost:8000',
        changeOrigin: true,
        ws: true, // WS /monitor/{run_id}
        rewrite: (p) => p.replace(/^\/api/, ''),
      },
    },
  },
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    globals: false,
    css: false,
  },
})
