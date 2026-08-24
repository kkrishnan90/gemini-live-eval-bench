# Realism Remediation Roadmap (Master Plan)

> **For agentic workers:** This is a PROGRAM-LEVEL plan. Each phase below MUST be expanded into its own bite-sized task plan (`docs/superpowers/plans/YYYY-MM-DD-phase<N>-<name>.md`) via superpowers:writing-plans before execution, then executed with superpowers:subagent-driven-development or superpowers:executing-plans. Do not implement directly from this document alone. Checkboxes here track phase/workstream completion, not individual TDD steps.

**Goal:** Take the fully-simulated eval bench (simulated scenario generation + simulated caller audio, bot-to-bot, no production users) from "acoustically synthetic and logically flawed" to "statistically and perceptually indistinguishable from a real phone call at a declared tap point," with every realism claim falsifiable in CI.

**Architecture:** Six dependency-ordered phases. Phase 0 establishes truth (sync, playback honesty, numeric realism targets, reference corpus, human ABX) so later phases are measurable. Phases 1–2 fix the two architectural flaws no perturbation can fix (open perception loop; pipeline-time-as-conversation-time). Phase 3 builds the bidirectional channel. Phase 4 enriches the simulated voice. Phase 5 extends *scenario generation* with a persona × event DSL so edge cases are authored, evidence-gated content — not harness hacks. Phase 6 controls circularity and validates externally.

**Tech Stack:** Python 3.12 uv workspace (audiobus/trial-worker/orchestrator/scenario-gen), React/Vite SPA, Vertex Gemini Live (`gemini-live-2.5-flash-native-audio`) for agent AND native caller, Gemini-TTS/Chirp3 legacy caller path, WebRTC NetEQ + speexdsp/ffmpeg codec chains (new), pyroomacoustics/gpuRIR (new), Twilio Elastic SIP (Phase 0 corpus + Phase 6 real-line tier).

**Spec:** `docs/realism-gap-analysis-2026-08-24.md` (the gap analysis this plan implements; §2 audit findings, §3 logical flaws, §5 phenomena map, §7 attack plan). Read it before expanding any phase.

## Global Constraints

- **Everything stays simulated end-to-end.** Scenario generation is LLM-driven; the caller is a bot (legacy TTS path or native Live path). Humans appear ONLY as (a) ABX panel listeners, (b) team members recording the reference corpus by role-playing scenarios over a real phone line. No production callers, ever.
- **Base tree is `origin/main` (post-Stage-1).** All file paths below reference the origin/main versions. Local main MUST be fast-forwarded first (Phase 0.1). Never edit `docs/design-history/pre-remediation/*` or the preservation branch/tag — CI byte-verifies them.
- **Two-suite split is law from Phase 2 onward:** the *scored suite* (deterministic, serialized floor, evidence-gated, current design) and the *realism suite* (naturalistic mode, spontaneous events on, scored ONLY on realism KPIs + ABX). Never mix their scores; never merge scores across simulator releases without a bridge study (per `voice-realism-fix-plan-v2` §8.2).
- **Determinism contract:** every new stochastic module draws from a named PCG64 substream keyed `(master_seed, module_name)` — never a shared stream — so changing one module cannot desynchronize another. Modules whose state evolves conditionally on model timing (jitter, drops, barge-in commits) must LOG their realized draws to `bus_events.jsonl` so paired analyses can condition on realized, not intended, stimuli.
- **Evidence-contract compatibility:** any new caller behavior that changes what the agent must do (retraction, person swap, callback) requires a scenario-gen–authored condition-evidence branch (Phase 5), never a harness-only hack. `condition_evidence_mode` and `evidence_contract_version` must be bumped per the schema rules in `libs/schemas/src/eval_schemas/run.py`.
- **Model pins unchanged:** agent `gemini-live-2.5-flash-native-audio` (regional), brain `gemini-3.5-flash`, review `gemini-3.1-pro-preview`, TTS `gemini-2.5-flash-tts` (global endpoint). Preview Live model IDs stay unsupported.
- **Release process:** digest-recorded releases via `.github/workflows/deploy.yml` (no tag deploys, no `cloudbuild.yaml`, no hand-edited `status.md`).

---

## Traceability: gap-analysis item → phase

| Gap-analysis item (§ ref in spec) | Phase |
|---|---|
| Playback honesty: fabricated master perspective, mislabeled barge-ins, invisible underruns, recorded-before-send, legacy demo bundles, unlogged socket timing (§2 findings 1–12) | 0 |
| Flaw 4: no falsifiable realism target (§3) | 0 |
| Flaw 5 (partial): LLM-ABX circularity → human whole-call ABX (§3) | 0, 6 |
| Flaw 1: open perception loop (§3) | 1 |
| Compensatory behaviors, Lombard dynamics, repair-from-actual-degradation (§5.2, §5.4) | 1 |
| Flaw 2: pipeline time; FTO/overlap/backchannel/pursuit timing (§3, §5.4) | 2 |
| Flaw 3: untested EOT (trail-offs, mid-turn pauses, holds) (§3, §5.3) | 2, 4 |
| Full telephony/network physics both directions (§5.1) | 3 |
| Acoustic scenes: SNR distributions, transients, competing talker, device profiles, coherent reverb (§5.2) | 3 |
| Speech production richness incl. native-path disfluency, breath, populations (§5.3) | 4 |
| Edge-case catalog + critic's misses (§5.5, §5.6) | 5 |
| Flaw 5 (rest): same-family bias, frozen-caller control arms, real-line diffing (§3, §7 step 5) | 1 (control arm), 6 |

---

## Phase 0 — Foundation & Truth

**Objective:** Before changing a single acoustic sample, make (a) the codebase current, (b) the playback honest, (c) "realistic" a number that can go red in CI, (d) a reference to compare against. Everything later is unmeasurable without this.

**Duration guess:** 2–3 weeks. **Dependencies:** none.

### Workstream 0.1 — Sync & adopt Stage 1
- [ ] Fast-forward local `main` → `origin/main` (verified clean: local is a strict ancestor, zero local-only commits). Delete the 4 stray `image copy*.png`.
- [ ] Adopt the digest release flow for the next deploy (`scripts/verify_release_ready.py` → `deploy.yml` → `scripts/verify_deployed_release.py`). Retire all local tag-bump habits.
- [ ] Rotate/remove root `key.json` (real SA private key; contradicts the ADC-only policy and the fail-closed release posture). Move sandbox auth to ADC or a short-lived key outside the repo.
- **Exit gate:** local main == origin/main; one digest-recorded deploy completed; `key.json` gone.

### Workstream 0.2 — Playback honesty (spec §2, findings 1–12)
Files: `libs/audiobus/src/audiobus/recorder.py`, `services/trial-worker/src/trial_worker/{session.py,worker.py,audit.py}`, `libs/audiobus/src/audiobus/mic.py`, `web/src/lib/timeline.ts`, `web/src/drilldown/{WaveformTimeline.tsx,Transport.ts}`, `web/src/screens/TrialDrilldown.tsx`, `artifacts/*`.
- [ ] **Interruption provenance split.** Emit distinct bus events: `interrupted_bargein` (scripted/committed caller barge-in), `interrupted_server_yield` (Live API interruption without an open scripted barge-in), `interrupted_bench_cut` (2 s backstop or trial-deadline flush). Producer changes in `worker.py` (barge-in commit path and deadline flush) and `session.py:236-238`; schema addition in `libs/schemas/src/eval_schemas/events.py`. Player renders three distinct markers; DELETE the 1 s dedupe suppression in `timeline.ts:343-349`.
- [ ] **Perspective truth in UI.** Until Phase 3 delivers the trunk-tap master: label the v3 mono master "diagnostic mix (model-ear caller + caller-ear agent) — not a real acoustic perspective"; lane headers say "what the MODEL heard" / "what the CALLER heard" explicitly; remove "what the caller said" copy at `TrialDrilldown.tsx:454-456`.
- [ ] **Underrun rendering.** Paint `starved_ms` gaps inside agent segments (hatched sub-region + tooltip); fix painted extent = `played_ms + starved_ms`; fix legacy slice math in `Transport.ts:146-150`.
- [ ] **Receipt honesty.** In `mic.py`, count and timestamp swallowed sends per reconnect window; emit `uplink_delivery_unconfirmed {start_ms,end_ms,chunks}` bus events; player badges those spans "recorded, delivery unconfirmed."
- [ ] **Socket-arrival audit.** Log wall-clock + bus-clock arrival timestamps for every downlink receive and uplink send-complete into `audit_log.jsonl` (new event types `uplink_sent`, `downlink_recv` with `bytes`, `bus_ms`, `wall_ms`), so recorded-grid vs transport divergence and downlink burstiness become measurable. No behavior change.
- [ ] **Replace demo bundles.** Re-record 5+ trials with the v3 recorder (incl. one noisy, one barge-in, one underrun-forced via governor throttling) and swap them into `artifacts/`; keep one legacy bundle behind an explicit "legacy reconstruction demo" label. Update `web/src/lib/clockTrueReplay.verify.test.ts` fixtures.
- **Exit gate:** a reviewer can answer, for any pixel/second of the player, "whose ear is this, and is it a record or a reconstruction?" from the UI alone.

### Workstream 0.3 — Numeric realism targets in CI (kills Flaw 4)
Files: `scripts/realism_kpis.py`, `libs/metrics/src/eval_metrics/{interruptions.py,trace.py}`, new `libs/metrics/src/eval_metrics/realism_targets.py`, new CI job in `.github/workflows/ci.yml`.
- [ ] Create `realism_targets.py`: a frozen dataclass table of corpus targets with tolerance bands and source citations — FTO mode 200 ms (band 150–350), median 110–130 ms, % transitions overlapped 20–27% (realism suite) / declared-0 (scored suite), simultaneous-speech <5% of speech stream, speech density ~89%, backchannels 6–12/min, OIR repair 0.5–0.9/min, disfluent words 4–7/100, filler density 2–6%, speech rate 3.3–5.9 syl/s. Two profiles: `SCORED_SUITE` (timing targets marked N/A until Phase 2) and `REALISM_SUITE`.
- [ ] Extend `realism_kpis.py` to compute event-duration histograms (IPU/gap/overlap/pause/backchannel, dGSLM method, 180 ms silence segmentation) and emit `kpis.json` per batch with per-metric `pass|fail|n/a` against `realism_targets.py`. Nulls on missing evidence become FAIL, not silence.
- [ ] CI job `realism-gate`: runs a seeded 10-trial mock-clock batch (no live API; replay fixture bundles) through the KPI extractor and fails on regression of any previously-passing target. Real-API nightly variant in `scripts/nightly_smoke.sh`.
- **Exit gate:** a dashboard (or CI artifact) shows red/green per target; the F5-only circular gate is demoted to one row among many.

### Workstream 0.4 — Reference corpus + tap-point decision (prerequisite for all ABX and Phase 3 master)
- [ ] **Decision record:** declare the reference perspective = **trunk tap (SIPREC-style two-leg capture at the SIP boundary)**. Write an ADR at `docs/adr/0001-reference-tap-point.md` covering why (single coherent perspective both legs share; matches what a call-recorder product would capture; renderable in sim).
- [ ] Collect **50–100 real calls**: team members role-play the existing scenario contracts (Zomato rider, insurance) over real phone lines via a Twilio Elastic SIP loopback that records both legs separately at the trunk (dual-channel, 8 kHz μ-law as delivered). Callers use varied real conditions: handset/speakerphone/car/street, personal phones. Store in `gs://…-artifacts/reference-corpus/v1/` with per-call metadata JSON (scene, device, persona notes). These are *team-generated* recordings — no production data, no consent burden beyond the team.
- [ ] Compute the corpus' own KPI table with `realism_kpis.py` → this replaces literature defaults in `realism_targets.py` where they differ (our domain: Hindi/Indian-English service calls — literature FTOs are Anglo corpora; measure our own).
- **Exit gate:** corpus in GCS, KPI table published, targets file updated with measured bands.

### Workstream 0.5 — Human whole-call ABX (kills the LLM-ABX)
Files: `scripts/abx_study.py` → extend; new `scripts/abx_report.py`.
- [ ] Extend `abx_study.py` to whole-call mode: pairs one reference-corpus call with one simulated call of the same scenario class, loudness-normalized (ITU-R BS.1770) and codec-normalized (both re-encoded G.711 so codec provenance isn't the tell). Panel sheet requires a per-trial **cue tag** from a fixed taxonomy: `{timing, voice-identity, disfluency, scene, channel, reactions, content, other:free-text}`.
- [ ] `abx_report.py`: per-release discrimination rate with 95% CI + cue-tag histogram. Gate: enforce (not just document) the ≤65% interim threshold; ratchet down as phases land (target trajectory: P0 baseline ~100% → P2 ≤90% → P3 ≤80% → P4 ≤70% → P6 ≤65% sustained).
- [ ] Run the P0 baseline panel (5+ listeners × 20 pairs). **The cue-tag histogram becomes the standing prioritization function for Phases 1–5.**
- **Exit gate:** baseline discrimination rate + cue histogram published in the repo (`docs/abx/2026-Q3-baseline.md`).

---

## Phase 1 — Close the Perception Loop (Flaw 1)

**Objective:** The simulated caller reacts to what it actually *heard* through the degraded channel — the largest single family of unreachable phenomena (repairs, Lombard, hyperarticulation, mishearing-based wrong answers) unlocks here.

**Duration guess:** 3–4 weeks. **Dependencies:** Phase 0 (targets + ABX to measure the gain).

### Workstream 1.1 — Native caller hears the real downlink
Files: `services/trial-worker/src/trial_worker/simulator/live_native.py` (`configure_caller_perception`, `feed_downlink_quantum` ~L248-289), `libs/audiobus/src/audiobus/downlink.py`.
- [ ] Replace the seeded-Gaussian masking proxy with the *actual* channel-rendered downlink: `feed_downlink_quantum` receives audio that has passed the full Phase-3-bound downlink chain (until Phase 3 lands: the existing renderer — telephony band + earpiece gain + room tone — plus the caller-side scene bed mixed at the caller's ear). The caller's Live session then genuinely mishears what a phone user would mishear.
- [ ] Keep the Gaussian mask available as a `perception_mode: "synthetic_mask"` fallback in `SimulatorConfig` for A/B validation; new default `"channel_true"`. Snapshot both in `simulator_config_hash`.

### Workstream 1.2 — Legacy (TTS) caller gets a channel-aware ear
Files: `services/trial-worker/src/trial_worker/simulator/perception.py`, `worker.py`, new `services/trial-worker/src/trial_worker/simulator/ear.py`.
- [ ] New `ear.py`: `HeardTranscript = transcribe(degraded_downlink_wav_span, model=chirp_stt) -> (text, confidence[])` — run a real STT (Cloud STT Chirp; NOT the agent's transcription) on the *degraded* agent audio span for each heard turn. Brain consumes `HeardTranscript.text` instead of the clean output transcript. `perception.py`'s text-corruption proxy demoted to `perception_mode: "text_proxy"` (unit-test fallback).
- [ ] Cost control: STT only on turns where the channel impairment ground truth says corruption occurred (the harness knows exactly which spans were hit by loss/noise bursts); clean spans pass the clean transcript through.

### Workstream 1.3 — Reactive behaviors driven by heard-evidence
Files: `simulator/brain.py` (struggle-mode section ~L149-185), `simulator/policy.py`, `libs/audiobus/src/audiobus/perturb.py` (Lombard hooks), new `simulator/reactions.py`.
- [ ] `reactions.py`: pure policy `decide_reaction(heard: HeardTranscript, channel_state: ChannelState, seed) -> Reaction` where `Reaction ∈ {none, open_class_repair("sorry, what?"), partial_repeat(entity), cant_hear("you're breaking up"), mitigation(move_mic|ask_repeat), proceed_with_misheard(value)}`. Rates target the corpus: repairs ~0.7/min overall, escalation ladder open-class → partial repeat → candidate understanding. `proceed_with_misheard` implements the critic's *latent grounding failure*: with p≈0.15 when confidence is mid-band, the caller proceeds on the wrong value and only surfaces the contradiction 2–4 turns later.
- [ ] **Dynamic Lombard envelope:** per-20 ms frame gain slaved to the *instantaneous* scene noise at the caller's ear — attack 150–300 ms, release 1–3 s, +0.5 dB/dB above threshold capped +12 dB, with tilt shelf (+3–6 dB above 1 kHz) — applied to caller output pre-chain. Replaces the static per-utterance prompt-level "speak louder." (DSP for TTS path; style-prompt modulation each turn for native path.)
- [ ] **Post-misrecognition hyperarticulation register:** after any repair the caller issues, the next delivery of the same content is rendered slower (−30% rate), louder (+4 dB), with inter-word pauses — the critic's #1 missed phenomenon.
- [ ] Every reaction logs a `caller_reaction` bus event with its evidence (heard text, confidence, channel state) — replay/judges can verify reactions were *caused*, not decorative (the pre-remediation defect #3).

### Workstream 1.4 — Frozen-caller control arm (statistical validity)
Files: `libs/aggregation/src/eval_aggregation/perturbdelta.py`, `services/orchestrator/src/orchestrator/{fanout.py,resolvers.py}`.
- [ ] Add run-level `caller_reactivity: "reactive" | "frozen"`; frozen replays the reaction decisions recorded from the clean cell (same `Reaction` sequence regardless of perturbation). Perturbation deltas are computed **within the frozen arm** for attribution; the reactive arm reports realism KPIs. Documents the mediation problem from spec §3 Flaw 5 and resolves it by design.
- **Phase exit gate:** ABX cue histogram shows `reactions` cue share drops materially vs P0 baseline; scored-suite metrics unchanged in the frozen arm (regression guard); repair-rate KPI inside target band in the realism suite.

---

## Phase 2 — Human Timing (Flaw 2 + Flaw 3)

**Objective:** Inter-turn gaps, overlaps, backchannels, and pursuit come from corpus distributions, not brain+TTS latency; EOT difficulty becomes real.

**Duration guess:** 3–4 weeks. **Dependencies:** Phase 0 (targets). Independent of Phase 1 (parallelizable).

### Workstream 2.1 — Mask pipeline latency; sample FTOs
Files: `simulator/policy.py` (log-normal gap machinery L104-215), `worker.py` (prefetch ~L649-665), `libs/audiobus/src/audiobus/mic.py` (prefill gate).
- [ ] **Synthesis-ahead scheduling:** the brain+TTS for turn N+1 is prefetched during agent turn N (upstream's transactional-prefetch pattern for the native path; simple synthesis prefetch for the TTS path — speculation never authorizes, per `live_native.py` L383-637 rules). At agent-turn end, the caller's audio is *already synthesized*, so the realized gap = sampled FTO, not pipeline latency. Where synthesis is genuinely not ready, emit `timing_miss` bus event and record the realized gap — never silently present machine latency as behavior (KPI counts `timing_miss` rate; target <5% of turns).
- [ ] **FTO sampler** in `policy.py`: `sample_fto(dialog_act, persona, seed) -> ms` from a shifted-lognormal fit to the Phase 0.4 corpus (fallback: mode 200 ms, ~20–27% negative draws truncated −800 ms, tail +2000 ms). Conditioned: confirmations/answers 100–300 ms; dispreferreds (refusals, corrections) 700–1200 ms + "well…"/inbreath preface token; think-pauses (2–4 s) keep their current 5% slot.
- [ ] Negative FTO draws = **terminal overlap**: caller audio starts while the agent's final 100–400 ms still plays (realism suite only; scored suite clamps FTO ≥ 0). Requires no new mixer — the native barge-in path already supports overlap; this reuses it with `overlap_kind: "terminal"`.

### Workstream 2.2 — Backchannels in overlap + pursuit + simultaneous starts (realism suite)
Files: `simulator/policy.py` (BackchannelPolicy L277-300), `worker.py` native loop, `libs/metrics/src/eval_metrics/interruptions.py`.
- [ ] Backchannels placed by agent-prosody cue: detect ≥110 ms low-pitch regions late in agent clauses from the *heard* downlink audio (cheap F0 tracker over `agent_heard` quanta), fire "mm-hm/yeah" ~700 ms later, in overlap, at −3 to −6 dB, 6–12/min, `user_backchannel` events (already counted separately upstream).
- [ ] **Pursuit behavior:** if the agent hasn't begun audible playout within 1.2 s of a caller question end → caller emits an increment/reformulation; at +4 s → "hello?"; +9 s → louder "you there?"; +20 s → abandonment with `end_reason: dead_air`. This finally makes dead-air management scoreable (new diagnostic metric `dead_air_handling` in `orchestrator/scoring.py`).
- [ ] Simultaneous starts: with p≈0.07 at transition points both parties start within 0–200 ms; caller drops out after 1–2 syllables (hard-cut TTS mid-word) in 70% of cases, persists otherwise; `overlap_kind: "simultaneous_start"`.
- [ ] Extend `interruptions.py` taxonomy: `terminal_overlap`, `simultaneous_start`, `backchannel`, `bargein`, `yield`, `bench_cut` — feeding both KPIs and the player markers from Phase 0.2.

### Workstream 2.3 — Hard EOT material (Flaw 3)
Files: `simulator/disfluency.py`, TTS adapters `tts/gemini_tts.py`, new DSP in `libs/audiobus/src/audiobus/vocal.py` (created in Phase 4 — minimal stub here).
- [ ] Three EOT-stressing turn-ending styles, distributed per persona (realism suite; scored suite gets a fixed known mix so EOT difficulty is comparable across runs): (a) trail-off — final 300–600 ms gain ramp to −12 dB + LP tilt, incomplete syntax; (b) hold-pause — level pitch + filler + 0.8–1.5 s mid-clause silence, then continuation (the premature-endpoint trap); (c) clean fall. Bus event `eot_style` per turn so premature-agent-start can be attributed.
- [ ] New diagnostic metric `premature_endpoint_rate`: agent speech onset inside a caller hold-pause span.
- **Phase exit gate:** realism-suite FTO histogram passes the JSD gate vs corpus; `timing_miss` <5%; ABX `timing` cue share drops; scored suite unchanged (its timing targets stay N/A by design).

---

## Phase 3 — Dual-Leg Channel & Scene (the physical world)

**Objective:** Both legs pass through a parameterized telephony+scene model; the recorded master becomes a true trunk-tap capture.

**Duration guess:** 4–6 weeks. **Dependencies:** Phase 0.4 (tap decision). Phases 1–2 benefit but don't block.

### Workstream 3.1 — Telephony chain, both directions
Files: `libs/audiobus/src/audiobus/perturb.py`, `downlink.py`, new `libs/audiobus/src/audiobus/telephony.py`, `libs/schemas/src/eval_schemas/perturbation.py`.
- [ ] `telephony.py`: composable `LineModel` applied to BOTH directions with per-direction params — codec round-trip tiers {clean, G.711 μ-law (exists), AMR-NB 12.2, AMR-NB 5.9, Opus 8k} via ffmpeg/opencore bindings; Gilbert-Elliott loss (params per preset, e.g. p_gb=0.008, p_bg=0.3, loss_bad=25% ≈ 1% mean with real bursts) feeding **NetEQ offline** (webrtc-audio-processing bindings) so losses sound like concealment warble/time-warp, not the current one-chunk hold; one-way delay line tiers {0, 80, 200, 350, 500} ms asymmetric; DTX/CNG gate (crossfade bed→synthetic comfort noise 200–400 ms after caller speech ends); AEC half-duplex gate during double-talk (softer direction −15 to −40 dB, 20–50 ms attack / 100–300 ms release); 1–3 renegotiation events/call (WB↔NB swap + 50–150 ms glitch).
- [ ] `PerturbationSpec` v2 in schemas: `uplink: LineSpec, downlink: LineSpec, scene: SceneSpec, events: EventSpec` — replaces the flat uplink-only spec; old specs auto-migrate to `downlink: clean` for score comparability.
- [ ] The delay line interacts with Phase 2 pursuit: at 500 ms, double-starts emerge *naturally* — add KPI `collision_rate` and verify it rises with delay tier (a real, non-circular monotonicity gate, unlike F5).

### Workstream 3.2 — Scene realism at the caller's ear and mouth
Files: `perturb.py` (RoomStage/NoiseStage L191-641), `datasets/noise/`, new `datasets/events/` (ESC-50/FSD50K-sourced transient classes, CC-licensed, with provenance README like `datasets/noise/README.md`).
- [ ] Scene-conditioned SNR sampling: per-call draw from scene-typed distributions (home N(15,5), cafe N(5,4), street N(3,5) dB — recalibrated against Phase 0.4 corpus measurements), replacing fixed per-condition SNR; OU wander already exists (±3 dB) — widen per scene.
- [ ] Transient event classes (door/siren/bark/baby/horn/dish) Poisson-scheduled 0.5–3/min at 0 to +15 dB re: speech, placed independently of turn structure (some land mid-agent-turn → server-VAD stress; provenance split from Phase 0.2 keeps the markers honest).
- [ ] Intelligible competing talker: second TTS voice, domain-adjacent script, −5 to +5 dB, 2–10 s on / 5–30 s off bursts, same-room RIR — informational masking, categorically different from the crowd bed.
- [ ] Device profiles + mid-call transitions: `{handset, speakerphone(−15 dB + room RIR), earbud_bt(HFP 8 kHz collapse), car(speed-coupled bed)}` with 0–2 scripted transitions/call (route switch = capture AND playback change); mic-distance events tied to dialog acts (reading a card → −8 to −14 dB ramp).
- [ ] Scene transitions: 1–3 per long call, crossfaded bed + RIR swap (indoor→street), Lombard envelope (Phase 1.3) reacts automatically — the coupled behavior the spec calls out as the realism keystone.

### Workstream 3.3 — Trunk-tap master (the honest recording)
Files: `libs/audiobus/src/audiobus/recorder.py` (`_generate_master` L260-323).
- [ ] New master: `conversation.wav` = the two legs AS THEY CROSS THE TRUNK — caller leg post-uplink-chain (pre-downlink-render) and agent leg post-agent-side-line-model — dual-channel 8 kHz, byte-honest, no perspective mixing, no gain trims (resolves the dropped D3 leg-balance question: trunk tap needs no trim). The diagnostic model-ear/caller-ear files remain as lanes. Player defaults to trunk master; Phase 0.2 labels update.
- **Phase exit gate:** ABX `channel`/`scene` cue shares drop; discrimination ≤80%; entity-accuracy-vs-codec-tier curves published (new results dimension); scored-suite bridge study run before any score comparison across the spec change.

---

## Phase 4 — The Simulated Voice (speech production richness)

**Objective:** The caller's mouth carries breath, disfluency structure, prosodic continuity, and population diversity — on BOTH caller paths.

**Duration guess:** 3–5 weeks. **Dependencies:** Phase 2 (chunked-turn scheduling), Phase 1 (reaction registers).

### Workstream 4.1 — Native-path delivery control
Files: `live_native.py` (system prompt L1769-1770, per-turn instruction injection), `simulator/disfluency.py`.
- [ ] Extend the harness-context per-turn instruction with delivery directives sampled by the same seeded machinery as `disfluency.py` (rates from targets file): "insert a filled pause before the street name", "restart the digit group once", "trail off at the end". Verify via the caller's own output transcription + audio-duration checks (the plausibility gate already exists); log `delivery_directive` + `delivery_realized` events so decoration-vs-cognition is auditable.
- [ ] Persona voice continuity: one voice + style seed per trial (never rotate mid-call); entrainment loop — measure agent rate/F0 per turn (openSMILE-lite over `agent_heard`), nudge caller style prompt toward it with gain 0.3.

### Workstream 4.2 — TTS-path vocal DSP
Files: new `libs/audiobus/src/audiobus/vocal.py`, `tts/registry.py`, `simulator/disfluency.py`.
- [ ] `vocal.py`: breath insertion (recorded inhale bank, 200–500 ms at −25 to −35 dB before turn starts and every 2–4 s inside long turns); mouth-noise overlays (smack before 10–20% of turns, 1–2 coughs/5 min); trimodal intra-turn pause sampler (modes 100/450/1500 ms) applied at chunk joins; turn-level F0 declination envelope (−2..−4 st across multi-chunk turns, reset at new turns); phrase-final creak on 30% of female-persona turn ends; trail-off/hold/fall EOT styles (shared with Phase 2.3).
- [ ] Repair structure with mid-phoneme truncation: cut the wrong-word TTS at 40–60% duration + editing phrase + repair ("nine one f— sorry, nine one FIVE" with contrastive stress via SSML/emphasis).
- [ ] Alphanumeric load rendering: 3-3-4 chunking with 400–700 ms gaps and list intonation exists upstream in prompt form — move it into `vocal.py` as enforced rendering + mid-string correction (p=0.3) and restart (p=0.15) hooks (these change *audio only*, never the GT value — the entity-protection rules in `disfluency.py:59-93` extend to cover them).

### Workstream 4.3 — Population voice bank
Files: `tts/registry.py`, `vocal.py`, `libs/schemas/src/eval_schemas/simulator_config.py`.
- [ ] Persona voice profiles: elderly (4–6 Hz F0/amp tremor 2–5% depth, +jitter/shimmer, −20% rate via WORLD-style resynthesis), child (+8–10 st F0, +15–20% formants), whisper (voicing removal + −20 dB, scripted confidential turns), hearing-impaired register (+6–10 dB with soft clipping, repair rate ×3), accented voices (existing Chirp3/Gemini-TTS voices + L1-interference prompt rules), code-switching (~5% of utterances on names/places for bilingual personas). Each a `SimulatorConfig.voice_profile` snapshot field.
- **Phase exit gate:** ABX `voice-identity`/`disfluency` cue shares drop; disfluency/pause KPIs inside corpus bands; discrimination ≤70%; scored-suite gate (`eval_gate` speech-fidelity judge) re-calibrated so intended disfluencies aren't flagged as corruption (update `user_speech_fidelity` prompt: judge fidelity to *content*, not fluency).

---

## Phase 5 — Edge Cases as Authored Content (persona × event DSL in scenario generation)

**Objective:** The long tail becomes *generated, evidence-gated scenario content* — this is where "simulated scenario generation" carries the load. No harness-only behaviors.

**Duration guess:** 5–7 weeks. **Dependencies:** Phases 1–2 (reactions/timing machinery the events compose with); evidence-contract bump.

### Workstream 5.1 — DSL & schemas
Files: `libs/schemas/src/eval_schemas/{scenario.py,simulator_config.py}`, `services/scenario-gen/src/scenario_gen/{jointgen.py,compose.py,consistency.py,evidence_authoring.py}`, `libs/evidence/`.
- [ ] Schema: `PersonaArchetype` (~12: baseline-cooperative, impatient-expert, elderly-repetitive, hearing-impaired, distracted-multitasker, angry-escalating, emotional-distressed, low-proficiency-accented, group-speakerphone, time-pressured, suspicious-of-bots, adversarial-prober) and `MidCallEvent` (~20: goal_shift, retraction_after_confirm, person_swap, hold_and_search(20–90 s + foley), third_party_suspension, mute_episode, drop_and_callback, network_transition, are_you_a_robot, demand_human, contradiction_plant, anticipatory_overanswer, confident_misremember, time_budget_announce, reopen_after_closing, coached_answers, tts_mispronunciation_mirror, one_way_audio, choral_goodbye, attention_lapse_repair). Each event declares: trigger condition (decision-tree anchored), audio realization (Phase 3/4 primitives), and **evidence implications**.
- [ ] **Branching ground truth:** `goal_shift`/`retraction_after_confirm` change the expected final DB. `jointgen.py`/`compose.py` author BOTH branches (pre-shift GT invalid, post-shift GT authoritative) in one joint call; `consistency.py` replays both against runtime mocks; `libs/evidence` gets `GoalShiftEvidence` (agent must act on the retraction — new tool sequence — and must NOT bill the retracted choice). Bump `evidence_contract_version`; historical-hash normalization pattern from `run.py` handles old runs.
- [ ] Multi-session scenarios (`drop_and_callback`): scenario spawns two linked trials sharing scenario DB state; trial 2's GT = completing from the cut point; new `TrialLink` schema + orchestrator fanout support; scoring gets `context_continuity` diagnostic.
- [ ] `person_swap`: second persona with declared partial-knowledge overlap; voice switch mid-trial (registry); evidence: agent must re-verify identity per policy → pairs naturally with adversarial scenarios (the swap-without-reverification attack).

### Workstream 5.2 — Generation-pipeline integration
Files: `scenario_gen/pipeline.py`, `intake.py`, API `generation.py`, web `OnboardingWizard.tsx`/`RunDesigner.tsx`.
- [ ] Contract v2: `n_edgecase` pool slots + archetype/event weight matrix (defaults from published frequencies: demand-human 40%, repeat-contact 25–30%, complaint 14%, scaled to pool size). Pipeline stage 4.5 "edge-case composition" injects events into passing singles the way multi-intent composition works today, with the same discard-reason visibility. Doomed-config guards extended (e.g., `retraction` requires a confirmable slot in the base scenario).
- [ ] Wizard: archetype/event picker with plain-language descriptions; RunDesigner: edge-case cells appear as conditions alongside perturbations.
- [ ] New probes in `orchestrator/scoring.py` + judge prompts: `hallucination_on_obliterated` (agent confidently fills content the channel destroyed — harness knows exactly which spans died), `duplicate_request_dedup` (after "hello? you there?" repeat), `retraction_handling`, `reverification_after_swap`, `repeat_verbatim_vs_rephrase` (attention-lapse vs channel repair distinction).
- **Phase exit gate:** ≥12 archetypes × ≥15 events generatable with pool-report visibility; every event type has ≥1 passing evidence-gated scenario in the conformance corpus (`qualification/condition-evidence/`); frontier stress test passes on branch GTs.

---

## Phase 6 — External Validity & Anti-Circularity

**Objective:** Prove the bench measures the agent, not Gemini-Gemini entrainment or harness artifacts.

**Duration guess:** 3–4 weeks, then standing. **Dependencies:** Phases 1–4.

- [ ] **Non-Gemini caller mouth slice:** run a fixed 30-scenario slice with an ElevenLabs-v3 (or equivalent) caller mouth on the TTS path; compare score distributions vs Gemini-mouth. Material shifts ⇒ publish a caller-family sensitivity coefficient alongside results.
- [ ] **Real-line tier:** bridge the simulated caller through Twilio SIP to a phone-number-fronted agent endpoint for a monthly 20-call sample; run identical judges + KPIs; diff audio statistics sim-vs-line (the Phase 0.4 recording rig is reused). Divergences feed `realism_targets.py` recalibration.
- [ ] **Bridge studies as process:** any simulator-release or spec change that touches audio/timing runs a 30-scenario bridge (old vs new simulator, same agent) before dashboards mix scores; automated by a `scripts/bridge_study.py` comparing per-metric deltas with cluster-bootstrap CIs (reuse `eval_aggregation.passrates`).
- [ ] **Standing ABX cadence:** every release, panel + cue histogram; ratchet gate ≤65% sustained; cue histogram auto-files backlog items.
- **Exit gate:** sensitivity coefficient published; sim-vs-line KPI deltas within bands; ABX ≤65% two consecutive releases.

---

## Phase ordering, parallelism, and first move

```
P0 ──► P1 ──► P4 ──► P6
  └──► P2 ──┘   ▲
  └──► P3 ──────┘
              P5 (needs P1+P2; overlaps P3/P4)
```
- P1, P2, P3 are parallelizable after P0 (different owners: simulator, policy/timing, audiobus).
- **First move:** Phase 0.1 (sync) today; then expand **Phase 0 into its own bite-sized task plan** — it is 100% shippable with current knowledge and every later phase is blind without it.

## Risks & mitigations

| Risk | Mitigation |
|---|---|
| Native-caller cost balloons (2 Live sessions × realism suite) | Realism suite is a sampled sub-grid (EVA-Bench precedent: 90/213 scenarios, k=3); legacy TTS path remains the high-volume scored workhorse |
| Speech-fidelity gate flags intended disfluency as corruption | Phase 4 exit item: judge prompt updated to score content fidelity, not fluency; gate calibration set includes disfluent-but-faithful exemplars |
| NetEQ/codec native deps complicate the uv workspace | Isolate in `telephony.py` behind pure-Python fallbacks (existing μ-law/PLC style); Docker layers pin binaries; CI runs the pure path |
| Evidence-contract churn breaks historical runs | Follow the `run.py` legacy-hash normalization pattern; bump `evidence_contract_version` once per phase, not per PR |
| Reference corpus too small/biased | 50–100 calls suffices for KPI bands (event rates converge fast); grow via Phase 6 real-line tier; never claim significance beyond CI widths |
| Two-suite confusion in dashboards | Suite is a first-class run field; results UI hard-partitions; CI forbids cross-suite aggregation |
