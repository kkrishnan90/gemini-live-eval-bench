# Live Eval Bench — web SPA (Phase 10)

The six-screen React app over the FastAPI service (`services/api`): onboarding
wizard → scenario studio → run designer → live monitor → results → **trial
drill-down** (the product — synchronized dual-waveform audio forensics).

## Stack

Vite + React 18 + TypeScript (strict), react-router, TanStack Query, Recharts
(diagnostics), hand-rolled components/canvas for everything else. Tests:
vitest + @testing-library/react + MSW.

## Running

```bash
cd web
npm install
npm run dev          # http://localhost:5173
```

The dev server proxies `/api/*` (HTTP + the `/monitor/{run_id}` WebSocket) to
the API service at `http://localhost:8000` — override with
`VITE_API_TARGET=http://host:port npm run dev`.

```bash
npm test -- --run    # vitest, single pass
npm run build        # tsc -b && vite build
npm run lint         # oxlint
```

## Artifact bundles

A bundle is the per-trial artifact set: `user.wav` (16 kHz, timeline-aligned,
keeper silence included), `agent.wav` (24 kHz, as-played), `bus_events.jsonl`,
`audit_log.jsonl`, `manifest.json`, `completion.json`, `trial_result.json`.
`src/lib/timeline.ts` documents how these map onto one bus-time axis.

In API mode (`/trials/:trialId`) the same screen resolves artifact links from
`GET /trials/{id}/artifacts`: http(s) links (fake-gcs / signed V4) are fetched
directly; `none-local` repo paths are served through the same `/artifacts`
dev mount.

## Screens ↔ routes

| Route | Screen |
|---|---|
| `/onboarding` | Onboarding wizard (§14-1, §4.3 contract + tool-name lint) |
| `/scenarios` | Scenario studio (§14-2, review via `POST /scenarios/{id}/review`) |
| `/runs/new` | Run designer (§14-3, live §15 cost estimate + `POST /runs`) |
| `/runs` | Runs list / context switcher home |
| `/runs/:runId/monitor` | Live monitor (§14-4, WS `/monitor/{run_id}`) |
| `/runs/:runId/results` | Results (§14-5, pass@1/@k/^k + CIs, Δ heatmap) |
| `/trials/:trialId` | Trial drill-down (§14-6) |

## Design notes

Surfaces, inks and chart colors instantiate the dataviz reference palette
(brand-neutral placeholder — swap in `src/theme.css` + `src/lib/palette.ts`).
Light/dark theme via the sidebar toggle (`data-theme`) with OS-scheme default;
trial lifecycle states use the reserved status palette with a labelled legend,
never color alone.
