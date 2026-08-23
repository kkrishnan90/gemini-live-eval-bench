# Live Eval Bench - Status

**As of:** 2026-08-22 05:45 UTC
**Project / region:** `account-pocs` / `us-central1`
**Deployed release:** `v0.10.0` (in-distribution realism + EVA parity)

## Production State

| Component | Current state |
|---|---|
| API / Orchestrator / Web / scenario-gen | All `v0.10.0`, Ready |
| API `/health` 200; one user UAT run present (`run-…-mc3`, pre-v0.10 test data) |
| Plan of record: `docs/realism-v010-plan.md` (incl. EVA-Bench paper parity audit) |

## v0.10.0 — in-distribution realism & behavioral coupling (this release)

Workspace: **990 tests, ruff clean**; built via Cloud Build (canonical pipeline).

**Voice**: per-turn voice/style rotation (variant_for_trial finally wired);
barge-in conditions drop the flat Chirp3 voice → streamed natural Gemini-TTS;
acoustic filler cues (reduced "um…" forms) + pause markers; persona-coupled
presets from the paper (aggressive-impatient interrupts, elderly-slow asks
repeats, forgetful-disorganized self-corrects) coupling prompt+voice+timing.

**Noise scene**: dynamic event beds (≥8 min non-repeating stitch, top-crest
bursts replayed VAD-provocatively within ~6 dB of speech RMS, Poisson
schedule); voice IR convolution w/ seeded wet mix 10–30% (proximity persona);
near-field bed EQ; volume-fluctuation degradation stage (paper App G).

**Behavioral coupling** (fixes "model never interrupted"): SNR-conditioned
spontaneous interruptions (severity = (15−SNR)/15 scales probability to ≤0.35),
struggle-mode brain prompts reacting to `[unintelligible]` with natural repeat
requests, backchannels ON by default (trace builder now prices them out of
turn indexing), interruption-density KPI with monotonic-across-SNR-ladder gate.

**Measurement/parity**: `scripts/realism_kpis.py` (wpm/pauses/fillers/SNR/
leg-balance/interruption density), `scripts/abx_study.py` blind harness,
`scripts/variance_decomposition.py` (paper H.1/H.2 technique), full EVA
interruption tag set incl. `[speaker likely cut itself off]`; noise alias now
defaults to cafe-6dB with realistic ladder first.

## v0.9.1 — sidebar tag removal + clean-slate reset

## v0.9.0 — deployment-faithful playback & human caller (this release)

Full audit + fix plan in `docs/realism-fix-plan.md` (validated findings with
file:line refs). Four workstreams, all landed and workspace-green
(892 unit tests, ruff clean, vitest green):

1. **One acoustic scene for both legs** — agent leg now rendered through a
   downlink scene (`agent_heard.wav`: telephony band + earpiece gain + room
   tone) before the master mix; acoustic echo (AEC residue, −28 dB,
   40–120 ms jittered) injected into the uplink from played quanta. Kills the
   "cut/paste" two-worlds splice on `conversation.wav`.
2. **Realistic capture chain order** — single-channel AGC moved AFTER noise
   (noise-floor-adaptive gate), so the Lombard style prompt finally raises
   effective SNR (was acoustically cancelled by AGC-first ordering);
   telephony-band mic default; room-tone comfort floor replaces white hiss;
   G.711-style PLC concealment instead of digital-zero drop holes.
3. **Noise realism** — per-trial seeded bed phase (no more identical bed
   opening every trial); per-environment early-reflection profiles; realistic
   SNR ladder presets added (`noise-cafe-6db`, `noise-street-4db`,
   `noise-traffic-in-4db`, `noise-crowd-3db`) alongside existing ids.
4. **Human caller simulator** — brain temperature 0.0→0.7 + natural-speech
   prompt section; text-level disfluency layer (fillers/false-starts/
   hesitations, entity-safe, deterministic); grouped natural entity reading
   (`AB1234` → "A B, 12, 34" + occasional NATO hint); log-normal turn gaps
   with think/fast tails; persona-driven spontaneous barge-ins (impatient
   0.15/default 0.05, earliest-wins merge with scripted spec); backchannel
   slot behind `enable_backchannels` flag (off by default until trace-builder
   prices them); caller-side mishearing under noise via `PerceptionFilter`
   (corrupts only simulator input, never artifacts).
5. **Recording masters** — mono dual-leg `conversation.wav` (real capture
   format; legacy stereo matrix behind flag), new `user_dry.wav` pre-chain
   track, wall-clock-deficit padding kills user/agent timeline drift,
   manifest `format_version: 3` (additive keys).

Deploy note: images built for `linux/amd64`; rolled via Cloud Run v2 API
patches (services flat template; job nested under `template.template`);
scenario-gen job REST patch has a binding quirk — used dockerized gcloud.

## v0.6.0 — new real noise beds, early barge-in, honest interruption markers (this release)

1. **Two new noise conditions** (real CC-BY recordings, sources in
   `datasets/noise/README.md`): `noise-traffic-in-10db` — genuine Indian
   street traffic (Alleppey, Kerala rush hour; honk-dense segment selected by
   burst detection) — and `noise-crowd-10db` — dense crowd chatter (walla).
   Wired end-to-end: beds → orchestrator presets (aliases `traffic`/`crowd`)
   → Run designer checkboxes → glossary. Live-verified spectra in perturbed
   `user.wav` (traffic LF 0.57/mid 0.42 with horns; crowd speech-band 0.61).
2. **`bargein-early`** — hard barge-in that fires 5–25% into the agent's
   playout, while the model is typically still generating, so the server
   genuinely cancels generation (unlike `bargein-p1`'s 30–70% window, which
   usually lands after `turn_complete` and only cuts local playback).
   Live-verified: 6 playout cuts (e.g. played 0.5 s / unheard 8.6 s) plus
   server-side `interrupted` cancellations in one trial; trial still scored
   (TC 1.0, speech fidelity 0.5 — the metric pricing the interruptions).
3. **Interruption markers disambiguated** in the drill-down: red filled
   triangle = caller barge-in (playout cut, with played/unheard tooltip and
   hatching); hollow amber circle = model yield (server VAD notice — the
   model's early answer was cancelled; nothing was cut from played audio;
   common in noisy trials without any barge-in condition). 1 s dedupe when
   both describe the same moment; audit notices no longer cause false
   hatching; legend split; glossary gained a "Model yield" entry.

## v0.5.2 — explainable deterministic metrics, Guide tab, generation coherence (this release)

1. **"No judge rationale recorded" fixed**: `task_completion` and
   `turn_taking` are deterministic (DB comparison / recorded timing), so
   their scorecards now explain the computation instead of the judge
   fallback — task completion renders the actual DB differences in plain
   language ("orders.X.helper_dispatched — expected true, but it was never
   set"); turn-taking shows measured agent response times. Card retitled
   "Metric scorecards"; deterministic rows tagged.
2. **Guide tab** (`/guide`, last nav entry): 7-step "How to run an
   evaluation" walkthrough + searchable 53-term glossary (EVA-A, EVA-X,
   pass@1/@k/^k, reliability gap, perturbation, barge-in, VAD, validation
   gate, all six metrics, …) with per-term anchors, written for
   non-technical users; copy mirrors the app's own phrasing.
3. **Generation/runtime coherence (root-cause fix for recurring TC≡0 on
   generated scenarios)**: for domains with a registered runtime toolset
   (zomato), scenario-gen now reconciles ground truths by replaying
   expected_tool_calls against the RUNTIME mocks (registry ignore-fields
   applied, generated-mock drafting skipped); irreproducible flows are
   discarded with reasons. Live scenario
   `…request-heavy-order-helper-100` (GT invented `helper_dispatched`)
   repaired in DB; validation trial after repair: **TC = 1.0**.

## v0.5.x — natural caller voice, seamless turn-taking, honest barge-in paint (this release)

1. **Caller voice → Gemini-TTS** (`hi-in-natural-f`: `gemini-2.5-flash-tts`,
   voice Aoede, conversational-Hindi style prompt). Chirp 3: HD (top Chirp
   tier, but no style control — the robotic read) remains only for barge-in
   conditions, per the spec §3 rule (they need audio before full synthesis).
   Selection is per-trial in the consumer; covered by tests.
2. **Reply prefetch**: the simulator's brain+TTS now run under the tail of
   agent playback (turn_complete fires at generation end, seconds before
   playback ends) — a real caller formulates their reply while listening.
3. **Streaming synthesis**: `GeminiTtsAdapter.synthesize_stream`
   (`generate_content_stream`, cumulative-resample with guarded stable
   prefix) + `Pacer.pace_stream` (2 s safety prefill + ≥1.25× synthesis-rate
   gate; mid-utterance stalls filled with silence and reported as
   `underrun_ms` — an unbroken uplink is a Live-API VAD requirement).
   **Live result: inter-turn gaps fell from 3.7–9.8 s to 0.48–1.73 s**
   (0 underruns, all utterances streamed) — inside the paper's 0.2–1.5 s
   real-caller band.
4. **Waveform overlap artifact fixed**: interrupted utterances emit no
   `agent_speech_end`, so index-paired start/end spans overlapped after a
   0 ms-played barge-in; the timeline now closes segments on `interrupted`
   (at played_ms), parses flush markers correctly (tuples, in order),
   clamps serial segments, and the Transport clamps slices so double-mixing
   is impossible. Paint == sound == reality (worker emission and metrics
   were verified correct; untouched).

## v0.4.2 — real ambience, aligned player, merged transcript (this release)

1. **Real noise beds**: `datasets/noise/{cafe,street,office}.wav` are now real
   CC0 recordings (Internet Archive, "The Designer's Choice UCS Collection —
   AMBIENCES", Nicholas A. Judy; sources/licenses in `datasets/noise/README.md`)
   — café crowd babble, street traffic, office room tone; 60 s each with a
   crossfaded loop point. Live-verified: the perturbed trial's noise floor has
   the real bed's spectrum (speech-band 0.56 vs the old brown-noise synthetic).
   `generate_beds.py` is retained as a clearly-labeled synthetic fallback.
2. **Player/waveform sync**: legacy user WAVs drifted up to 17 s behind bus
   time (pre-gap-fill recordings) and the player used two different wrong
   mappings. New `web/src/lib/align.ts` pins user audio to bus time (exact via
   `channels.user.timeline_origin_ms` on new recordings; energy-anchor
   detection on legacy ones); Transport and WaveformTimeline consume identical
   slices, so audible position always equals the painted playhead.
3. **Silences**: the long gaps are real pipeline latency (~1 s simulator brain
   + several seconds TTS synthesis per turn, streamed in real time). The
   player now has a default-on "Skip long pauses (agent thinking time)" toggle
   (jumps dual-lane silences > 1.5 s) plus a "speech X of Y total" readout.
   Backend follow-up noted: emit tts_start/tts_end bus events to label gaps.
4. **Transcript dedupe**: one row per utterance — canonical user text is the
   input transcription ("as heard"), anchored at speech start, matched to
   turns by causality+similarity; the simulator script appears only as an
   expandable "script differs" line; one unified turn-numbering scheme.

## v0.4.x — five user-reported bugs fixed (this release)

1. **"Perturbations don't generate perturbed voices"** — root cause was the
   per-day default run id: the perturbed launch 409'd and was never persisted,
   so the visible run was clean-only. The pipeline itself was correct
   (recorder taps post-perturbation; `user.wav` is exactly what the model
   heard). Fixed: unique default run ids (v0.3.6), 409 surfaced as a
   `role="alert"` callout with auto-regenerated id. Validated live: perturbed
   trial `user.wav` quiet-window RMS 223.6 vs 0.0 clean (café bed + μ-law
   audible in playback).
2. **Report undiscoverable** — pass-rate cells were invisible buttons and the
   CI whisker read as a slider. Results now has an explicit **"View trial
   report →"** button per row, link-styled stat cells (whisker moved outside
   the button), per-trial records auto-load on mount, and the report panel
   scrolls into view and takes focus.
3. **EVA-A always zero** — three causes fixed: (a) faithfulness rubric now
   matches the EVA-Bench paper (read-back skips with matching tool args =
   minor rating 2; rating 1 reserved for materially-impactful violations; new
   prompt hash `28f6a67c…`); (b) harness `expected_tool_calls` no longer fed
   to the judge as "policy"; (c) `verify_rider` mock now journals
   `riders.<id>.verified=true` into the DB, matching generated ground truths
   (baseline scenario GT updated in repo + live DB). Validated live: EVA-A
   pass@1 = 0.5 on the combined-perturbation cell; faithfulness graded (0.5
   observed); remaining 0.0s are reasoned major-violation verdicts.
4. **No explainability on failing metrics** — drill-panel rows now show
   per-metric pass/fail chips, expand to the judge's rationale (lazy
   `GET /trials/{id}`), an aggregate failure sentence sits under the report
   heading, drill-down scorecards auto-open failing metrics, the diagnostics
   panel no longer filters out `tool_call_validity`/`authentication_success`,
   and the live monitor shows metric pills + first failing rationale for
   scored trials. Raw judge `rating` + cited `violations[]` now persisted in
   `scores.json`.
5. **Scenario studio too technical / kanban-like** — single unified list with
   filter chips ("Needs review / Approved for runs / Discarded / Needs
   edits"), plain-language status pills (fixes the Discard-button vs
   "rejected"-status mismatch), stress badge → "Feasibility check" copy
   without model ids, cards lead with the caller's goal, actions renamed
   "Approve for runs" / "Discard" with a helper line.
6. **Waveform visual fix (added mid-goal)** — removed the full-height tinted
   turn bands behind the waveforms (the "slight dark background" boxes);
   marks now sit on a clean lane surface.

Also hardened (root cause of today's 2 `failed_infra` trials): duplicate
concurrent executions of one trial (gate-rerun republish + Pub/Sub
redelivery) no longer clobber each other — per-execution scratch dirs,
idempotency guard (terminal/mid-pipeline redeliveries ack+skip), honest
`post_execution_failure` end reason, and a crash-proof consumer loop
(poison messages and recovery failures can no longer kill the subscriber).

## Validation run (deleted after verification)

`run-validate-v040`: 2 scenarios × (clean + combined café-noise+μ-law), 4/4
scored, 0 failed_infra, 2 gate reruns handled cleanly. TC=1.0 on 3 trials
(the earnings scenario was structurally 0 before the verified-flag fix); the
one TC=0 was a genuine noise-induced mishearing (order id `…MM` vs `…MN`).
EVA-X 0.5 both cells; EVA-A 0.0 clean / 0.5 combined — discriminating, not
degenerate.

## Current data state — CLEAN SLATE (all previous records removed)

- Cloud SQL: only scenario `zomato-rider-closure-helper-001` (**approved**,
  GT includes `verified: true`) and agent config `zomato-rider-hi-v1`.
- GCS artifacts bucket: empty. Pub/Sub worker + DLQ: empty. BigQuery: no tables.
- `/runs` → `[]`; deleted runs/scenarios/jobs return 404.
- Zomato example retained in code: `docs/samples/*`, `scripts/build_zomato_scenario.py`,
  web prefill. Airline exists only as an internal test fixture (not wired).

## Model Pins

Unchanged: live `gemini-live-2.5-flash-native-audio` (us-central1);
simulator/Flash judges `gemini-3.5-flash`; Pro tier `gemini-3.1-pro-preview`
(faithfulness prompt re-pinned at `28f6a67c…` — recalibrate before comparing
to pre-v0.4.0 runs); caller TTS `hi-IN-Chirp3-HD-Aoede`.

## Verification (v0.6.0)

- Python **725 passed**; web **141 passed** (+11 marker/glossary tests); tsc/build/ruff green
- Live 4-trial validation on v0.6.0: 4/4 scored, 0 failed_infra; new-bed spectra confirmed in recordings; early barge-in produced real mid-generation server cancellations
- Validation run deleted; user's three runs untouched

## Verification (v0.5.2)

- Python **724 passed** (+5 scenario-gen gate tests); web **130 passed** (+12 Guide, +1 diffLine); tsc/build green
- Live: repaired scenario trial scored TC=1.0; Guide + deterministic-explanation strings verified in the served bundle
- User runs untouched (3 retained); only the v052 validation run deleted

## Verification (v0.5.1)

- Python: **720 passed** (+streaming pacer/adapter/worker prefetch tests); web: **117 passed** (+overlap bookkeeping tests); ruff + tsc + builds green
- Live trial on v0.5.1: scored, all 6 caller utterances streamed (`streamed: true`, `underrun_ms: 0`), gaps 0.48–1.73 s
- Current data: only the user's own run `run-2026-07-15-093836-16r` retained; validation runs deleted

## Verification (v0.4.2)

- Python: 711 passed; Web: **98 tests** (19 align + 9 timeline added); tsc + build green
- Live: 2-trial validation on real beds (clean + café 10 dB): both scored, TC=1.0 under real babble, spectra verified, `timeline_origin_ms` present

## Verification (v0.4.0/1)

- Python: **711 passed** (`-m "not integration"`); ruff check + format clean
- Frontend: **70 tests passed**; `tsc -b` clean; production build green
- Terraform: fmt/validate green; applies for v0.4.0 and v0.4.1 (5 changed each)
- Live: 4-trial validation matrix, perturbed-audio spectral check, raw judge
  verdict persistence, CORS artifact fetches — all verified via API
- Browser / Playwright: **not used**, per instruction

## Remaining Operational Work

- Rotate `key.json` → Workload Identity Federation.
- Terraform state → versioned GCS backend.
- BigQuery export + scheduled smoke workflow.
- Human-labeled judge calibration set (required for the re-pinned faithfulness judge).

## References

- Runbook: `docs/runbook.md` · Spec: `docs/live-eval-bench-gcp-reference.md`
- Zomato sample: `docs/samples/zomato-rider-support-hi-in.md`
