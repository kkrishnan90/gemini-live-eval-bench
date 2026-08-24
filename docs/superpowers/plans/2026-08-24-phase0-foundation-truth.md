# Phase 0: Foundation & Truth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the playback honest (provenance-true markers, perspective-true labels, visible underruns, receipt badges, socket-arrival logging) and make realism falsifiable (numeric corpus targets + CI gate, whole-call human ABX tooling, reference-corpus tooling, tap-point ADR).

**Architecture:** Backend adds a `cause` field to `interrupted` bus events at the single emitter (`PlayoutQueue.flush`) and threads it from the three call-site families (server yield / bench deadline / bench barge-in backstop); the SPA classifies markers from `cause` instead of the current heuristic+dedupe. New pure-Python modules `realism_targets.py` (frozen target table) and KPI gating extend the existing `scripts/realism_kpis.py`; `scripts/abx_study.py` gains a whole-call human-study mode and an enforcing report script. Human-dependent items (corpus recording, ABX panel, key rotation, digest deploy) get tooling + a checklist, never silent skips.

**Tech Stack:** Python 3.12 (uv workspace, pytest, numpy-only analysis scripts), TypeScript/React/vitest, GitHub Actions CI.

**Spec:** `docs/realism-gap-analysis-2026-08-24.md` §2 (findings 1–12), §7 step 0; roadmap Phase 0 in `docs/superpowers/plans/2026-08-24-realism-remediation-roadmap.md`.

## Global Constraints

- Base tree: `origin/main` = `4e4c63d` (already fast-forwarded; baselines: **1239 Python tests, 212 web tests, all green**).
- Work on branch `feat/phase0-foundation-truth`; commit per task; conventional-commit messages.
- Never touch `docs/design-history/pre-remediation/*`, the `wip/preserve-20260823-pre-remediation` branch/tag, or `status.md`.
- `BusEvent` schema is deliberately permissive (`extra="allow"`, open `type` str) — new fields/vocab are additive, never breaking; downstream consumers must tolerate their absence (legacy bundles).
- Python format/lint: `uv run ruff format . && uv run ruff check .` before every commit (CI enforces).
- Web: `npm test -- --run` and `npx tsc -b` must pass before every web commit.
- Run tests from repo root with `uv run pytest <path> -q`; web tests from `web/`.
- No new Python dependencies in this phase (numpy/stdlib only for scripts); no new npm dependencies.

## Status of pre-plan work (already done in-session, record only)

- [x] Fast-forward `main` → `origin/main` (`4e4c63d`); `uv sync --all-packages`; local branch `wip/preserve-20260823-pre-remediation` created from origin so `tests/test_design_history.py` passes (same as CI).
- [x] Baselines verified green: `uv run pytest -m "not integration"` → 1237 passed (+2 design-history); `cd web && npm test -- --run` → 212 passed.
- [x] `key.json` verified: gitignored (`.gitignore:20`), zero occurrences in `git log --all` history. Rotation remains a human item (Task 12).

---

### Task 1: `cause` field on `interrupted` bus events (emitter + call sites)

**Files:**
- Modify: `libs/audiobus/src/audiobus/playout.py` (`flush()` at ~L177-193; `AgentPlayoutTap`-side wrapper lives in worker)
- Modify: `libs/schemas/src/eval_schemas/events.py` (BusEvent field + docstring vocab)
- Modify: `services/trial-worker/src/trial_worker/session.py` (~L236-241 server-interrupted path)
- Modify: `services/trial-worker/src/trial_worker/worker.py` (`AgentPlayoutTap.flush` ~L291-292; deadline flush ~L736; native-loop backstop ~L907; native-loop deadline ~L950)
- Test: `libs/audiobus/tests/test_playout.py`, `services/trial-worker/tests/test_worker.py`, `libs/schemas/` tests

**Interfaces:**
- Produces: `PlayoutQueue.flush(cause: str = "unspecified") -> dict | None`; emitted bus event gains `cause` ∈ {`server_yield`, `bench_deadline`, `bench_bargein_backstop`, `unspecified`}; `AgentPlayoutTap.flush(cause=...)` passes through. `BusEvent.cause: str | None = None`.
- Consumed by: Task 2 (timeline.ts classification), Task 8 (KPI interruption breakdown).

- [ ] **Step 1: Write failing tests.** In `libs/audiobus/tests/test_playout.py` add:

```python
def test_flush_emits_cause(sink_and_queue):  # reuse the module's existing queue fixture pattern
    sink, queue = sink_and_queue
    queue.begin_utterance(turn=1)
    queue.feed(b"\x00" * 4800)  # 100ms @ 24k mono s16
    result = queue.flush(cause="bench_deadline")
    assert result is not None
    evt = next(e for e in sink.events if e["type"] == "interrupted")
    assert evt["cause"] == "bench_deadline"


def test_flush_default_cause_is_unspecified(sink_and_queue):
    sink, queue = sink_and_queue
    queue.begin_utterance(turn=1)
    queue.feed(b"\x00" * 4800)
    queue.flush()
    evt = next(e for e in sink.events if e["type"] == "interrupted")
    assert evt["cause"] == "unspecified"
```

Adapt fixture/feed call names to the file's existing test helpers (read the file first; it already tests `flush()` emitting `interrupted`). In `services/trial-worker/tests/test_worker.py`, extend the existing deadline-flush test (search for `interrupted` assertions) to assert `cause == "bench_deadline"`, and the barge-in backstop test to assert `cause == "bench_bargein_backstop"`. In `services/trial-worker/tests/test_session.py`, extend the server-interruption test to assert `cause == "server_yield"`.

- [ ] **Step 2: Run to verify failure.** `uv run pytest libs/audiobus/tests/test_playout.py -q` → FAIL (`flush() got an unexpected keyword argument 'cause'` / KeyError `cause`).

- [ ] **Step 3: Implement.**
  - `playout.py flush()`: signature `def flush(self, cause: str = "unspecified") -> dict[str, float] | None:`; change emit line to `self._sink.emit("interrupted", self._clock.now_ms(), cause=cause, **result)`. Docstring: add one line listing the vocabulary and that `cause` records *who cut playout*, not why the model stopped.
  - `events.py`: add `cause: str | None = None  # for interrupted: server_yield|bench_deadline|bench_bargein_backstop` to `BusEvent`; add the vocabulary note to `BusEventType.INTERRUPTED`'s comment.
  - `worker.py` `AgentPlayoutTap.flush`: `def flush(self, cause: str = "unspecified"): return self._queue.flush(cause=cause)`; call sites: L736 → `queue.flush(cause="bench_deadline")`; L907 → `tap.flush(cause="bench_bargein_backstop")`; L950 → `tap.flush(cause="bench_deadline")`.
  - `session.py` L237: `flush_result = self._playout.flush(cause="server_yield")` (the playout handle here is the worker's tap; the keyword passes through). Keep the audit-log `interrupted` emit unchanged.

- [ ] **Step 4: Run full backend suite.** `uv run pytest libs/audiobus services/trial-worker libs/schemas -q` → PASS; then `uv run pytest -m "not integration" -q` → 1239+ pass.

- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat(audiobus): interrupted bus events carry cause provenance"`

---

### Task 2: Player classifies interruptions from `cause`; three marker kinds; dedupe suppression removed

**Files:**
- Modify: `web/src/lib/timeline.ts` (Interruption type ~L60-80; bus-cut pass ~L293-337; audit-notice pass + dedupe ~L339-357; `INTERRUPT_DEDUPE_WINDOW_MS` ~L280-292)
- Modify: `web/src/drilldown/WaveformTimeline.tsx` (markers ~L380-434; legend ~L441-466)
- Test: `web/src/lib/timeline.test.ts`, `web/src/drilldown/WaveformTimeline.test.tsx`

**Interfaces:**
- Consumes: `BusEvent.cause` from Task 1 (absent on legacy bundles).
- Produces: `Interruption.kind: 'caller_bargein' | 'model_yield' | 'bench_cut'`; `Interruption.provenance: 'cause' | 'heuristic'`.

- [ ] **Step 1: Write failing tests** in `timeline.test.ts` (follow the file's existing event-fixture builder style):

```ts
it('classifies cause=server_yield with no committed barge-in as model_yield', () => {
  const t = buildTimeline(mkEvents([
    busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
  ]), fixtures)
  expect(t.interruptions).toHaveLength(1)
  expect(t.interruptions[0].kind).toBe('model_yield')
  expect(t.interruptions[0].provenance).toBe('cause')
})

it('classifies cause=server_yield during a committed barge-in window as caller_bargein', () => {
  // simulator_barge_in_trigger audit event within 2000ms before the cut
  const t = buildTimeline(mkEvents([
    auditEvent({ type: 'simulator_barge_in_trigger', busMs: 4500 }),
    busInterrupted({ busMs: 5000, cause: 'server_yield', played_ms: 800, unplayed_ms: 400 }),
  ]), fixtures)
  expect(t.interruptions[0].kind).toBe('caller_bargein')
})

it('classifies bench causes as bench_cut', () => {
  for (const cause of ['bench_deadline', 'bench_bargein_backstop']) {
    const t = buildTimeline(mkEvents([busInterrupted({ busMs: 5000, cause })]), fixtures)
    expect(t.interruptions[0].kind).toBe('bench_cut')
  }
})

it('legacy bundles (no cause) keep the old heuristic and mark provenance=heuristic', () => {
  const t = buildTimeline(mkEvents([busInterrupted({ busMs: 5000 })]), fixtures)
  expect(t.interruptions[0].kind).toBe('caller_bargein') // old behavior preserved
  expect(t.interruptions[0].provenance).toBe('heuristic')
})

it('does NOT suppress a model_yield near a bench_cut (dedupe removed for caused events)', () => {
  const t = buildTimeline(mkEvents([
    busInterrupted({ busMs: 5000, cause: 'bench_deadline' }),
    auditInterrupted({ busMs: 5200 }), // Live API notice 200ms later
  ]), fixtures)
  expect(t.interruptions.map(i => i.kind).sort()).toEqual(['bench_cut', 'model_yield'])
})
```

`busInterrupted`/`auditEvent`/`mkEvents` — use the file's existing fixture helpers (they exist; match their exact names/shapes when writing the test).

- [ ] **Step 2: Run to verify failure.** `cd web && npx vitest run src/lib/timeline.test.ts` → FAIL (kind type / classification).

- [ ] **Step 3: Implement in `timeline.ts`.**
  - Extend the `Interruption` interface: `kind: 'caller_bargein' | 'model_yield' | 'bench_cut'; provenance: 'cause' | 'heuristic'`.
  - Bus-cut pass: if `e.cause` present → `provenance:'cause'`; `bench_*` → `bench_cut`; `server_yield` → `caller_bargein` iff a `simulator_barge_in_trigger` (audit stream) exists within the preceding 2000 ms, else `model_yield`; `unspecified` → fall through to heuristic. If `e.cause` absent → existing heuristic path, `provenance:'heuristic'`.
  - Audit-notice pass: keep the dedupe skip ONLY for `provenance:'heuristic'` bus markers (legacy); when the nearby bus marker has `provenance:'cause'`, always emit the `model_yield` marker (the causes are independent facts now). Update the L280-292 comment block accordingly.
  - Update the doc comment at L67-77 (it currently asserts bus `interrupted` = scripted barge-in only — now false).

- [ ] **Step 4: WaveformTimeline markers + legend.** Add a third marker glyph for `bench_cut` (square outline, uses the existing marker-drawing pattern at L413-434) and a heuristic-provenance visual (dashed outline). Legend rows: "Caller barged in", "Model yielded (server)", "Bench cut (deadline/backstop)", "reconstructed (legacy)". Extend `WaveformTimeline.test.tsx` with a render assertion per kind (follow existing marker tests).

- [ ] **Step 5: Full web suite + typecheck.** `cd web && npx tsc -b && npm test -- --run` → 212+ pass.

- [ ] **Step 6: Commit.** `git commit -am "feat(web): interruption markers carry true provenance; bench cuts and server yields no longer masquerade as caller barge-ins"`

---

### Task 3: Perspective-true labels (UI copy + recorder docstrings)

**Files:**
- Modify: `web/src/screens/TrialDrilldown.tsx` (lede ~L450-460; lane headers)
- Modify: `libs/audiobus/src/audiobus/recorder.py` (docstrings ~L200-235 master-claims; module head ~L1-10 "exactly the PCM the model heard" claim)
- Test: `web/src/screens/TrialDrilldown.test.tsx`

**Interfaces:** none produced; pure honesty. Copy strings below are the contract — use them verbatim.

- [ ] **Step 1: Write failing tests** asserting the new copy renders:

```ts
it('labels lanes by whose ear they represent', () => {
  renderDrilldown(v2Bundle)
  expect(screen.getByText(/what the model heard \(caller leg, post-channel\)/i)).toBeInTheDocument()
  expect(screen.getByText(/what the caller heard \(agent leg, as played\)/i)).toBeInTheDocument()
})

it('labels the mixed master as a diagnostic mix, not a recording', () => {
  renderDrilldown(v2Bundle)
  expect(screen.getByText(/diagnostic mix — combines two different ears; not a real acoustic perspective/i)).toBeInTheDocument()
})
```

- [ ] **Step 2: Verify failure** (`npx vitest run src/screens/TrialDrilldown.test.tsx`).
- [ ] **Step 3: Implement.** Replace the lede sentences at ~L454-456 ("what the caller said" / "the audio the model generated but nobody ever heard") with: user lane header "What the model heard (caller leg, post-channel)"; agent lane header "What the caller heard (agent leg, as played)"; master playback row subtitle "Diagnostic mix — combines two different ears; not a real acoustic perspective". Hatched-region tooltip becomes "cut at this point — N ms of buffered audio discarded (contents not captured)". Remove any copy promising audio that doesn't exist.
- [ ] **Step 4: Recorder docstrings.** `recorder.py`: module head — change "exactly the PCM the model heard" to "the PCM recorded immediately before uplink send (delivery unconfirmed during reconnect windows — see `uplink_delivery_unconfirmed` events)"; `_generate_master` docstring — delete the "call recorder in the room" claim, replace with "diagnostic mono sum of two different listening perspectives (model-ear user leg + caller-ear agent leg); NOT a physically recordable signal. A true single-perspective master lands in Phase 3." Python tests: none needed (docstrings), but run `uv run pytest libs/audiobus -q` to be safe.
- [ ] **Step 5: Full web suite; commit** `git commit -am "fix(web/audiobus): label playback perspectives truthfully"`

---

### Task 4: Underruns visible and geometrically correct

**Files:**
- Modify: `web/src/lib/timeline.ts` (agent segment build ~L215-278: extents; new `starvedSpans` on segments)
- Modify: `web/src/drilldown/WaveformTimeline.tsx` (paint starved sub-regions)
- Modify: `web/src/drilldown/Transport.ts` (~L141-170 legacy slice scheduling comment + starvation offset)
- Test: `web/src/lib/timeline.test.ts`, `web/src/drilldown/WaveformTimeline.test.tsx`

**Interfaces:**
- Consumes: `underrun` bus events (`BusEventType.UNDERRUN`, fields incl. `starved_ms`) and `agent_speech_end.starved_ms` — both already emitted by `playout.py`.
- Produces: `AgentSegment.starvedSpans: Array<{startMs: number, durMs: number}>`; painted extent = `played_ms + Σstarved`.

- [ ] **Step 1: Failing test:**

```ts
it('agent segment extent includes starvation and exposes starved spans', () => {
  const t = buildTimeline(mkEvents([
    agentSpeechStart({ busMs: 1000 }),
    underrun({ busMs: 1400, starved_ms: 300 }),
    agentSpeechEnd({ busMs: 2700, duration_ms: 1400, starved_ms: 300 }),
  ]), fixtures)
  const seg = t.agentSegments[0]
  expect(seg.endMs - seg.startMs).toBe(1700) // 1400 played + 300 starved
  expect(seg.starvedSpans).toEqual([{ startMs: 1400, durMs: 300 }])
})
```

- [ ] **Step 2: Verify failure.**
- [ ] **Step 3: Implement.** In the agent-segment builder, accumulate `underrun` events between `agent_speech_start`/`end` into `starvedSpans`; painted segment end = start + played + Σstarved (matches the audible gap-filled WAV). WaveformTimeline paints starved spans as a distinct hatched style inside the segment (reuse `hatchExtent` pattern with a different stroke) + tooltip "playout starved N ms (network/generation stall) — silence was audible". In `Transport.ts` legacy path, when a slice's manifest span includes starvation, keep wav-cursor math unchanged but document it; v2 path needs no audio change (master already contains the gap) — this task is paint/label truth.
- [ ] **Step 4: Suites pass; commit** `git commit -am "feat(web): render playout starvation; painted extents match audible time"`

---

### Task 5: Receipt honesty — `uplink_delivery_unconfirmed` events + player badge

**Files:**
- Modify: `libs/audiobus/src/audiobus/mic.py` (send-swallow block ~L236-245; grid loop `_run`)
- Modify: `web/src/lib/timeline.ts` (new `unconfirmedSpans` output), `web/src/drilldown/WaveformTimeline.tsx` (badge strip), `web/src/screens/TrialDrilldown.tsx` (banner when any span exists)
- Test: `libs/audiobus/tests/test_mic.py`, `web/src/lib/timeline.test.ts`

**Interfaces:**
- Produces (backend): bus event `uplink_delivery_unconfirmed {timestamp_ms, duration_ms, chunks}` emitted via the same `self._sink` used for `user_speech_start` (mic.py L276), fired when a swallow-run ENDS (first successful send after ≥1 swallow) and at `aclose()` if a run is still open.
- Produces (web): `timeline.unconfirmedSpans: Array<{startMs, durMs}>`.

- [ ] **Step 1: Failing backend test** in `test_mic.py` (reuse its existing fake-send/fake-clock harness):

```python
async def test_swallowed_sends_emit_unconfirmed_span(mic_harness):
    mic, sink, sends = mic_harness
    sends.fail_next(3)  # 3 chunks fail (reconnect window), then succeed
    await mic.run_for_chunks(6)  # helper: advance 6 grid ticks
    spans = [e for e in sink.events if e["type"] == "uplink_delivery_unconfirmed"]
    assert len(spans) == 1
    assert spans[0]["chunks"] == 3
    assert spans[0]["duration_ms"] == pytest.approx(3 * mic.chunk_ms)
```

Adapt harness names to the file's existing fixtures (it already tests best-effort sends).

- [ ] **Step 2: Verify failure.**
- [ ] **Step 3: Implement in `mic.py`.** Track `self._swallow_started_ms: float | None` and `self._swallow_chunks: int`. In the `except Exception` arm: on first swallow set start=grid_ms; increment count. On a successful send with an open run (and in `aclose`): emit `uplink_delivery_unconfirmed` with `duration_ms = grid_ms - start`, `chunks`, then reset. Keep the existing comment; append "the span is disclosed via uplink_delivery_unconfirmed".
- [ ] **Step 4: Web.** `timeline.ts` collects the events into `unconfirmedSpans`; WaveformTimeline draws a thin amber strip over those spans on the user lane, tooltip "recorded, delivery unconfirmed (session reconnect)"; TrialDrilldown shows a banner "N s of caller audio has unconfirmed delivery" when total > 0. Web test mirrors Task 4's pattern.
- [ ] **Step 5: Both suites; commit** `git commit -am "feat(audiobus/web): disclose uplink spans with unconfirmed delivery"`

---

### Task 6: Socket-arrival audit events (`uplink_sent` / `downlink_recv`)

**Files:**
- Modify: `services/trial-worker/src/trial_worker/session.py` (`_send` wrapper ~L307-313; `drain_turn` audio-dispatch path ~L141-260)
- Modify: `libs/schemas/src/eval_schemas/events.py` (AuditEventType vocab additions)
- Test: `services/trial-worker/tests/test_session.py`

**Interfaces:**
- Produces: audit events `uplink_sent {bus_ms, wall_ms, bytes}` (after each successful realtime send) and `downlink_recv {bus_ms, wall_ms, bytes, turn}` (per received audio message). `wall_ms` comes from `time.monotonic()*1000` — wall-clock is allowed here because these are diagnostics, never replay inputs (state this in the comment).
- Rate control: aggregate per 500 ms bus-time bucket (one event per bucket with summed bytes/count) so audit logs don't balloon (~2 events/s/direction max).

- [ ] **Step 1: Failing test** in `test_session.py` (reuse its fake-Live-connection harness): drive one turn with two audio messages; assert audit log contains ≥1 `downlink_recv` with `bytes > 0` and, after a send, ≥1 `uplink_sent`.
- [ ] **Step 2: Verify failure.**
- [ ] **Step 3: Implement** bucketed emitters as small helper `_emit_io(kind, nbytes, turn)` on `AgentLeg`; call from the send wrapper and the audio-dispatch branch of `drain_turn`. Add both names to `AuditEventType`.
- [ ] **Step 4: Suite; commit** `git commit -am "feat(trial-worker): audit socket-arrival timing for both directions"`

---

### Task 7: `realism_targets.py` — the frozen target table

**Files:**
- Create: `libs/metrics/src/eval_metrics/realism_targets.py`
- Modify: `libs/metrics/src/eval_metrics/__init__.py` (export)
- Test: `libs/metrics/tests/test_realism_targets.py` (create)

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class TargetBand:
    metric: str  # key matching realism_kpis output fields
    lo: float | None  # None = unbounded side
    hi: float | None
    unit: str
    source: str  # citation string
    applies_to: str  # "scored" | "realism" | "both"


SCORED_SUITE: tuple[TargetBand, ...]
REALISM_SUITE: tuple[TargetBand, ...]


def evaluate(kpis: dict[str, float | None], suite: str) -> dict[str, str]:
    """metric -> 'pass'|'fail'|'n/a' (None value => 'fail' unless band is None-tolerant)."""
```

- Bands (initial literature values; Task 11's corpus tooling recalibrates later): `speech_rate_wps` 2.0–3.3 ("both"; ≈3.3–5.9 syl/s), `filler_density_pct` 2–6 ("realism"), `pause_ratio` 0.10–0.45 ("both"), `overlap_pct` 5–15 ("realism") / 0–1 ("scored"), `interruption_density_per_min` 0.5–6 ("realism"), `leg_loudness_delta_db` −6–6 ("both"), `user_snr_db` scene-declared ±4 dB ("both", `n/a` when no scene), `timing_miss_rate` None (reserved, Phase 2), `gap_median_ms` 100–350 ("realism", `n/a` until Phase 2 emits it).

- [ ] **Step 1: Failing tests:** `evaluate` returns `pass` inside band, `fail` outside, `fail` on None for a required band, `n/a` for metrics whose `applies_to` excludes the suite or that are reserved; every band has a non-empty `source`.
- [ ] **Step 2: Verify failure.** `uv run pytest libs/metrics/tests/test_realism_targets.py -q`
- [ ] **Step 3: Implement** exactly the interface above (pure stdlib dataclasses; no numpy).
- [ ] **Step 4: Pass; commit** `git commit -am "feat(metrics): frozen numeric realism target bands with sources"`

---

### Task 8: KPI gating — `realism_kpis.py --gate` + event-duration histograms

**Files:**
- Modify: `scripts/realism_kpis.py`
- Test: `tests/test_realism_kpis_gate.py` (create at repo root `tests/`, alongside the release-script tests; scripts are importable under pytest per commit `f295532`)

**Interfaces:**
- Consumes: `eval_metrics.realism_targets.evaluate`; existing per-trial KPI dict; bus events.
- Produces: `--gate {scored,realism}` flag → per-trial and aggregate verdicts; exit code 1 if any aggregate metric is `fail`; `--json` output gains `{"verdicts": {...}, "suite": ..., "histograms": {"gap_ms": [...bin edges/counts...], "overlap_ms": [...], "ipu_ms": [...]}}`. Histogram extraction: gaps = deltas between one leg's `*_speech_end` and the other's next `*_speech_start`; overlaps = negative gaps; IPUs = same-leg speech spans split on >180 ms silence (dGSLM convention — put the constant in a named module-level `IPU_SILENCE_MS = 180.0`).

- [ ] **Step 1: Failing tests** — build two tiny synthetic bundles in `tmp_path` (write minimal `bus_events.jsonl` by hand: one with human-like 200–300 ms gaps and one with 8 s gaps; no WAVs needed — acoustic KPIs degrade to null): assert (a) histograms extracted with expected counts, (b) `--gate realism` verdict fails the 8 s-gap bundle on `gap_median_ms`... note `gap_median_ms` is `n/a` until Phase 2 per Task 7 — so gate the failing bundle on `interruption_density_per_min`/`pause_ratio` instead; assert `gap_median_ms` reports `n/a`; (c) process exit code 1 on fail, 0 on pass (use `subprocess.run([sys.executable, "scripts/realism_kpis.py", ...])`).
- [ ] **Step 2: Verify failure.**
- [ ] **Step 3: Implement:** add `compute_histograms(bus_events) -> dict`, `gap_median_ms` + `pause_ratio` derivation from bus events (pause ratio already exists — reuse), wire `evaluate()`, aggregate rule = median across trials per metric, print a verdict table (plain text) and extend `--json`.
- [ ] **Step 4: Pass; ruff; commit** `git commit -am "feat(scripts): realism KPI gate with numeric verdicts and timing histograms"`

---

### Task 9: CI `realism-gate` job (fixture-based, no live API)

**Files:**
- Modify: `.github/workflows/ci.yml`, `Makefile`
- Test: the job itself (runs the Task 8 gate over repo fixture bundles)

**Interfaces:** consumes Task 8's exit-code contract; runs over `artifacts/live-trial-*` + `artifacts/live-pert-combined` in `--gate scored` mode with `--baseline-allow legacy` (new flag: metrics that fail ONLY because bundles are legacy/pre-v3 report `legacy-skip`, not `fail` — implement as: if the bundle manifest lacks `format_version >= 2`, acoustic-metric fails downgrade to `legacy-skip`; timing metrics still enforced).

- [ ] **Step 1:** Add `make realism-gate` target: `uv run python scripts/realism_kpis.py artifacts/live-trial-1 artifacts/live-trial-2 artifacts/live-trial-5 artifacts/live-pert-combined --gate scored --baseline-allow legacy --json > /tmp/kpis.json`.
- [ ] **Step 2:** Run locally; iterate the `--baseline-allow` downgrade in `realism_kpis.py` (with a unit test in `tests/test_realism_kpis_gate.py`: legacy bundle → `legacy-skip` not `fail`) until the target exits 0 for the current fixtures *honestly* (no band-widening: use `legacy-skip` only for missing-evidence cases).
- [ ] **Step 3:** Append a `realism-gate` job to `ci.yml` mirroring the existing python job's setup steps (uv install, `uv sync --all-packages`) + `make realism-gate`, uploading `/tmp/kpis.json` as an artifact.
- [ ] **Step 4:** Push branch; verify the job runs green in CI. Commit message: `ci: realism KPI gate over fixture bundles`

---

### Task 10: ADR 0001 — reference tap point

**Files:**
- Create: `docs/adr/0001-reference-tap-point.md`

- [ ] **Step 1: Write the ADR** (status: Accepted; context: spec §2 finding 1 + §3 Flaw "whose-ear"; decision: **trunk tap** — dual-channel capture of both legs as they cross the SIP boundary, 8 kHz μ-law as delivered; alternatives rejected: caller-handset capture (unrenderable device diversity), agent-leg-only (hides caller experience), diagnostic mix (not physical); consequences: Phase 3 master renders at trunk; ABX reference corpus recorded at trunk (Task 11 rig); judges continue on model-ear/caller-ear diagnostic legs until Phase 3 re-evaluation).
- [ ] **Step 2: Commit** `git commit -am "docs(adr): declare trunk tap as the reference acoustic perspective"`

---

### Task 11: ABX whole-call mode + enforcing report + corpus tooling

**Files:**
- Modify: `scripts/abx_study.py`
- Create: `scripts/abx_report.py`, `scripts/corpus_kpis.py`, `docs/reference-corpus.md`
- Test: `tests/test_abx_whole_call.py` (create)

**Interfaces:**
- `abx_study.py` gains `--mode {snippet,whole_call}` (default snippet, back-compat). Whole-call mode: pairs are whole WAV files matched by a `scenario_class` prefix in filenames (`<class>__<id>.wav`); every sheet row gains columns `cue_tag` (validated post-hoc against `CUE_TAGS = ("timing","voice-identity","disfluency","scene","channel","reactions","content","other")`) and `cue_note`; both files RMS-normalized to −23 dBFS and μ-law 8 kHz round-tripped into the study output dir (stdlib `audioop`-equivalent already exists in `libs/audiobus/src/audiobus/perturb.py` μ-law helpers — import from there; codec provenance must not be the tell).
- `abx_report.py`: reads completed sheet CSV + key CSV → prints discrimination rate with a 95% Wilson interval, per-cue histogram, and **enforces** `--max-rate` (default 0.65): exit 1 above it. Pure stdlib.
- `corpus_kpis.py`: runs the Task 8 KPI extractor over a directory of dual-channel reference WAVs (splitting channels into pseudo user/agent legs), emits the aggregate KPI table as JSON + a proposed `TargetBand` patch (printed, human-applied — targets stay hand-frozen).
- `docs/reference-corpus.md`: the recording runbook — Twilio Elastic SIP dual-channel recording setup, per-call metadata JSON schema `{scenario_class, scene, device, persona_notes, consent: "team-internal"}`, GCS layout `reference-corpus/v1/`, target: 50–100 calls, team role-play of existing scenario contracts.

- [ ] **Step 1: Failing tests:** whole-call pairing (two dirs of fake WAVs with matching class prefixes → pairs are class-matched, sides seeded-random); normalization applied (output WAVs within 0.5 dB of −23 dBFS RMS); `abx_report.py` exit codes (craft a 10-row sheet: 9/10 correct → exit 1; 5/10 → exit 0) and Wilson interval math against two hand-computed cases.
- [ ] **Step 2: Verify failure; implement; pass.** (Wilson: `p̂±z√(p̂(1−p̂)/n+z²/4n²) / (1+z²/n)`, z=1.96 — implement exactly.)
- [ ] **Step 3: Write `docs/reference-corpus.md`** per the interface above.
- [ ] **Step 4: ruff; commit** `git commit -am "feat(abx): whole-call human ABX with cue taxonomy, enforced gate, corpus KPI tooling"`

---

### Task 12: Human-action checklist + demo-bundle refresh runbook

**Files:**
- Create: `docs/phase0-human-actions.md`
- Modify: `scripts/nightly_smoke.sh` (add optional `CAPTURE_DEMO_BUNDLES=1` path) — only if trivially additive; otherwise document the manual capture in the checklist.

- [ ] **Step 1: Write `docs/phase0-human-actions.md`:** (1) record reference corpus per `docs/reference-corpus.md` (owner, target date, 50–100 calls); (2) run the P0 baseline ABX panel (≥5 listeners × 20 whole-call pairs; publish `docs/abx/2026-Q3-baseline.md` from `abx_report.py` output); (3) rotate/retire root `key.json` (superuser SA — decide ADC vs short-lived key; it is gitignored and absent from history, risk is workstation-level); (4) run one digest-recorded deploy end-to-end (`scripts/verify_release_ready.py` → tag → approve → `scripts/verify_deployed_release.py`) — requires WIF placeholders filled in `deploy.yml`; (5) capture ≥5 fresh v3 demo bundles (one clean, one noisy `cafe-6`, one `bargein-natural-p20`, one with forced underrun via `GOVERNOR_LIVE_CAP` contention, one adversarial) by running a small real run and copying `gs://…/trials/<run>/<trial>` bundles into `artifacts/`, replacing `live-trial-1..4`; keep `live-trial-5` renamed `legacy-reconstruction-demo` with a README line; then update `web/vite.config.ts` fixture list + `clockTrueReplay.verify.test.ts` fixtures and re-run web tests.
- [ ] **Step 2: Commit** `git commit -am "docs: phase 0 human action checklist"`

---

### Task 13: Phase-0 integration pass & PR

- [ ] **Step 1:** `uv run ruff format . && uv run ruff check . && uv run pytest -m "not integration" -q` → all pass.
- [ ] **Step 2:** `cd web && npx tsc -b && npm test -- --run` → all pass.
- [ ] **Step 3:** Re-read `docs/realism-gap-analysis-2026-08-24.md` §2 findings 1–12 and check off which are now closed (expected: 1 partial via labels [full fix = Phase 3 trunk master], 2 ✓, 3 = human item (bundles), 4 ✓ (disclosed), 5 partial (labels; capture impossible by design), 6 = Phase 3, 7 = Phase 3, 8 ✓, 9 partial (real socket timing now logged), 10 = Phase 2, 11 = unchanged (accepted), 12 = unchanged (accepted, sub-second)). Record this table in the PR body.
- [ ] **Step 4:** Push branch, open PR titled "Phase 0: playback honesty + falsifiable realism targets" with the gap-closure table; body ends with the standard Claude Code attribution.

## Self-review notes

- Spec coverage: findings 1,2,4,8,9 get code tasks; 3,5-partial are human/Phase-3 by design and explicitly routed (Task 12 / roadmap Phase 3); Flaw 4 → Tasks 7–9; ABX circularity → Task 11; tap decision → Task 10.
- Type consistency: `cause` vocabulary identical in Tasks 1, 2, 8; `TargetBand.metric` keys match `realism_kpis.py` field names (Task 8 consumes Task 7); `CUE_TAGS` fixed in Task 11 and referenced by Task 12's panel instructions.
- All test-file paths verified to exist post-sync except the three explicitly marked "create".
