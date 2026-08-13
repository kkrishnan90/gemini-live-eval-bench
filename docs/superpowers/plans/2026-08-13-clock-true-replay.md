# Clock-True Replay Implementation Plan (v0.8.1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. **DO NOT EXECUTE until the user has approved this plan.**

**Goal:** Replay is seamless and every sample of user and agent audio sits at its true wall-clock time — for new (v2) recordings by making capture clock-exact, and for legacy recordings by scheduling unmodified audio slices at event-log times. Zero audio postprocessing: no sample is ever edited, faded, trimmed, or re-leveled; the only lawful operation is *placement*.

**Grounding — how a real conversation works:** one shared wall clock, two independent speakers. Each party's speech occupies its true interval on that clock; silences are information (thinking time, network latency), not dead space; overlaps are genuine intersections; a call recording is a passive tap. Replay must reproduce placement, never reconstruct content.

**Architecture:** (A) Capture becomes clock-exact: the recorder epoch moves adjacent to the trial clock, the manifest records the *true* `timeline_origin_ms`, and `bus_time_ms_at_close` is stamped at the audio end, not after master generation. (B) The player becomes version-aware: v2 bundles play the master with a single origin offset; legacy bundles are scheduled slice-by-slice from `buildTimeline`'s segment model (events + flush markers = exact for the agent lane; a 4-tier priority chain for the user lane), with painting and playback fed from the SAME slices so picture == audio == markers. (C) Three drill-down defects are fixed (end-chip URL bug, unconditional lane labels, unplayed-tail hatching).

**Tech Stack:** Python 3.12 (audiobus recorder/worker), TypeScript/React + WebAudio (Transport, WaveformTimeline, TrialDrilldown, timeline.ts, align.ts), vitest + pytest.

## Global Constraints

- NO audio sample manipulation anywhere — scheduling and painting only.
- v2 (mixBuffer) playback path stays single-source; slice scheduling applies ONLY to `format_version !== 2` bundles.
- `buildTimeline` is the single source of truth: Transport and WaveformTimeline must consume the same slice model (the initial-commit bug was two different mappings).
- Markers/transcript are already bus-time-correct — do not touch their positioning.
- End-of-playback comes from the sentinel at `durationMs`, never buffer exhaustion.
- All existing v2 capture invariants (append-only user WAV, per-quantum agent, master mix) unchanged.
- Run Python tests: `.venv/bin/pytest libs/audiobus/tests services/trial-worker/tests -v` (test_smoke_integration is pre-existing credential-gated). Web: `cd web && npx vitest run && npx tsc --noEmit`.
- Validation fixtures: `artifacts/live-trial-5` (2.3 s user drift), `artifacts/live-pert-combined` (17.1 s lumpy drift, noise bed), `artifacts/probe-trial` (pure speech-concat vintage, user.wav == Σ sent_ms).

---

### Task 1: Capture clock-exactness (v2 recordings become sample-true)

**Files:** Modify `services/trial-worker/src/trial_worker/worker.py`, `libs/audiobus/src/audiobus/recorder.py`; tests in `libs/audiobus/tests/test_recorder.py`, `services/trial-worker/tests/test_worker.py`.

Three changes (audit findings: events lead WAVs by `start_time_ms` ≈ 2–20 ms unbounded; `durationMs` overshoots audio by `start_time_ms + Δclose` ≈ 0.25–2 s):

1. **Move `TrialRecorder(artifacts_dir, clock)` construction to immediately after `WallClock()`** in `TrialWorker.run` (currently clock at worker.py:319, recorder at :337 with noise-bed load + ScenarioDB deepcopy between them). Shrinks the epoch offset to sub-ms mkdir/wave-open cost.
2. **Write the true origin** in the manifest: `"timeline_origin_ms": self.start_time_ms` for both channels (recorder.py:278, 282 — currently hardcoded `0.0`).
3. **Fix the close stamp**: capture `now₁` once at close start; write `"bus_time_ms_at_close": self.start_time_ms + total_duration_ms` so the timeline ends exactly at the last audio sample instead of after ~0.25–2 s of stereo-master generation time.

Tests: recorder test constructing at VirtualClock t≠0 asserting manifest origin == construction time and close stamp == origin + WAV extent; worker-level test asserting `bus_events` first `user_speech_start` timestamp − manifest origin ≈ user.wav onset position (±1 chunk).

### Task 2: Fix the empty `end:` chip (direct trial_result link)

**Files:** `web/src/lib/artifacts.ts`, `web/src/drilldown/loadTrialBundle.ts`, `web/src/screens/TrialDrilldown.test.tsx`, `web/src/lib/artifacts.test.ts`.

Root cause: `loadTrialBundle.ts:62-66` derives the trial_result URL with `replace(/completion\.json$/, …)` which never matches API-mode URLs (query strings / percent-encoding), so completion.json's body is silently parsed as `TrialResultFile` and `end_reason` is undefined. The API already links `trial_result` directly; the web resolver drops the key.

Fix: add `trialResult: ['trial_result']` to `ResolvedBundle`/`KEYS` (artifacts.ts:37-46) and `fixtureBundle` (artifacts.ts:58-70); fetch `bundle.trialResult` in `loadTrialBundle` with the old derivation kept ONLY as fixture-mode fallback. Tests: artifacts.test.ts link-key test; TrialDrilldown full-render test (msw pattern at test lines 161-231) asserting the chip shows `goal_resolved` — including a handler whose completion URL carries `?alt=media` to pin the regression.

### Task 3: Version-aware timeline model + honest lane labels

**Files:** `web/src/lib/timeline.ts`, `web/src/drilldown/WaveformTimeline.tsx`, `web/src/screens/TrialDrilldown.tsx`, tests.

`buildTimeline` gains `formatVersion: number | null` and `timelineOriginMs: number` on `TimelineModel` (it already receives the manifest). WaveformTimeline lane captions become conditional:
- v2: `▲ user · 16 kHz · aligned to bus time` (true after Task 1) / legacy-scheduled: `▲ user · 16 kHz · re-anchored from event log` / legacy-fallback: `▲ user · 16 kHz · unaligned (legacy)`.
- Agent: v2 `as-played` / legacy `re-scheduled from event log`.
Badge tiers in TrialDrilldown: v2 → none; legacy with exact/anchored slices → "Legacy recording — timing reconstructed from event log"; legacy identity-fallback → existing "replay timing may be approximate" wording.

### Task 4: Legacy agent lane — exact slice scheduling + per-segment painting

**Files:** `web/src/drilldown/Transport.ts`, `web/src/screens/TrialDrilldown.tsx`, `web/src/drilldown/WaveformTimeline.tsx`, `web/src/lib/align.ts` (consume `agentSlices`, already in tree), tests.

The event log is EXACT for the agent lane (verified: Σ`duration_ms` == manifest agent duration to the float digit on every repo bundle). `model.agentSegments` already carries `{busStartMs, wavStartMs, durationMs}` including flush-marker snapping and interrupted `played_ms` prefixes.

- Transport regains slice scheduling for the legacy path only: when `formatVersion !== 2`, schedule `agentSlices(model)` as one `AudioBufferSourceNode` per slice — `src.start(t0 + (busStart − fromBusMs)/1000, (wavStart + intoSlice)/1000, remaining/1000)` — after `clampSlicesToNextStart`. Sentinel at `durationMs` unchanged. v2/mix path untouched.
- WaveformTimeline paints the agent lane per-segment from the same slices (mirror the existing user-slice painting mechanism at lines 89-95) instead of whole-buffer stretch (lines 96-100).
- Edge cases (all already modeled in timeline.ts, keep them): interrupted utterances consume only `played_ms`; dangling starts consume zero WAV; audit-log model-yields never consume WAV; `played_ms: 0` interrupts valid. `starved_ms` splitting is out of scope (all repo bundles have 0; note the limitation in a comment).

### Task 5: Legacy user lane — 4-tier placement priority chain

**Files:** `web/src/screens/TrialDrilldown.tsx` (replace the hardcoded identity slice at lines 269-273), `web/src/lib/align.ts` (add the Σ`sent_ms` concat tier), tests in `web/src/lib/align.test.ts`.

Priority chain, most-exact first (each tier fully deterministic, no sample edits):
1. **Manifest `timeline_origin_ms` present** → single slice at that bus offset (exact; also the v2 path after Task 1 if dual-buffer fallback is ever used).
2. **Pure-concat vintage** (`|user.duration_ms − Σ sent_ms| ≤ 100 ms`, e.g. probe-trial): per-turn slices with `wavStartMs` = cumulative `sent_ms`, `busStartMs` = each `user_speech_start.timestamp_ms` (exact, no heuristics).
3. **Energy anchoring** (`computeUserSlices`, already in tree with tests): per-turn onset detection pinned to `user_speech_start` bus times; trusted only when run count == turn count and anchors strictly increase (its existing guards).
4. **Identity fallback** → unaligned single slice + "approximate" badge tier (status quo, honest).

The chosen tier is reported on the model (e.g. `userAlignment: 'origin' | 'concat' | 'anchored' | 'unaligned'`) so Task 3's labels/badges reflect reality. Transport schedules the user lane from these slices on the legacy path; WaveformTimeline already accepts `userSlices`.

### Task 6: v2 playback origin correction

**Files:** `web/src/drilldown/Transport.ts`, `web/src/screens/TrialDrilldown.tsx`, tests.

With Task 1 the residual origin is sub-ms, but old-v2 bundles recorded between v0.8.0 and this fix carry a real (unrecorded → 0.0) offset, and future v2 manifests carry the true origin. Transport gains `originMs` (from `model.timelineOriginMs`): all source `offset` computations become `(fromBusMs − originMs)`, clamped ≥ 0; `durationMs` continues to come from the manifest close stamp (now exact after Task 1). Result: playhead, transcript rows, markers, painted peaks, and audio agree to within one 20 ms chunk on v2 bundles, and the dead-air gutter at the right edge disappears.

### Task 7: Unplayed-tail hatching fix

**Files:** `web/src/drilldown/WaveformTimeline.tsx` (lines 176-191), a first WaveformTimeline render test.

The "generated but never heard" hatch currently spans `busStartMs + playedMs → busEndMs`, but segments close at `busStartMs + playedMs`, so it renders a 2 px sliver. Fix: shade `xOf(busStart + playedMs) → xOf(busStart + playedMs + interruption.unplayedMs)` as a hatched REGION (no waveform — that audio isn't in agent.wav, by design). Cap at timeline end. Test with the synthetic interrupted-segment fixture from timeline.test.ts:336-357.

### Task 8: Verification

- Component tests against the three real fixtures: live-trial-5 (expect `anchored` or `concat` tier), live-pert-combined (17.1 s drift, noisy — expect `anchored`, verify agent slices land within ±50 ms of `agent_speech_start` events), probe-trial (expect `concat`, exact).
- Full suites green (Python + web + tsc).
- Manual A/B: one fresh v2 trial (zomato-rider-hi-v1, bargein-p1) — confirm transcript highlight, playhead, and audio coincide; one legacy bundle — confirm agent bursts now start exactly at their bus-event times and the drill-down markers sit ON the waveform edges.
- Deploy: build v0.8.1 images, roll services (same procedure as v0.8.0).
