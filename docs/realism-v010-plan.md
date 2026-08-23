# Realism Plan — v0.10.0 "in-distribution" (+ EVA-Bench paper parity)

Status: **plan of record**, approved by user. Combines: (1) realism overhaul
A–E, (2) behavioral-coupling workstream F, (3) paper-parity workstream G from
the EVA-Bench arXiv study (2605.13841v2).

## 0. EVA-Bench parity audit

Already implemented to paper spec (verified): bot-to-bot audio simulation;
goal+decision-tree+persona+DB+ground-truth scenarios; key-entity spoken
styles; 3 regeneration gates (valid-end / behavioral-fidelity / speech-
fidelity); Task Completion SHA-256; Faithfulness; Speech Fidelity (both
directions); Progression; Conciseness; Turn-Taking with identical constants
(M=0.5 cap, o_max=2000 ms, N_max=3, yield Δt_max=2000 ms, piecewise latency
curve, τ_tt=0.8); interruption transcript tags (`[likely cut off…]`);
diagnostics (tool validity, key entities/WER, auth); pass@1/@k/^k +
reliability gap; bootstrap CIs; paired sign-flip permutation + Holm;
judge calibration (κ) + stochasticity probe; perturbation axes accent/noise/
degradation/persona/barge-in.

**Missing from paper → adopted as tasks below:**
| Paper item | Where | Task |
|---|---|---|
| Connection degradation includes **volume fluctuation** (codec+loss+vol) | App G.1(a-b) | G1 |
| Behavioral personas couple **prompt + voice + behavior** (aggressive_impatient *interrupts*, elderly_slow *asks repeats*, forgetful *self-corrects*) | App G.1/G.2 | G2 |
| **Variance decomposition** (scenario / model×scenario / judge) + trial-count justification | App H | G3 |
| Interruption tag set completeness (`[speaker likely cut itself off]` variant) | App E.1/M.1.1 | G4 |
| ≥8 noise environments (airport, baby, music, static, coffee, construction, street, road) | App G.1 | G5 (asset-gated, optional) |
| Paper self-admitted gaps: no systematic interruptions, weak disfluencies | Limitations | Workstreams B/F exceed the paper |

## Workstreams & activities

### A — Objective realism measurement
- A1 `scripts/realism_kpis.py`: per-trial + run KPIs — speech rate (wpm),
  pause ratio, filler density, overlap %, SNR distribution, leg loudness
  delta, **interruption density** (yields+barge-ins+backchannels/min).
- A2 Reference targets from conversational-telephony literature embedded as
  defaults (≈170 wpm; fillers 2–6%; overlaps 5–15%; log-normal gaps median
  ~250 ms).
- A3 `scripts/abx_study.py`: blind discrimination harness (human-ready);
  interim LLM-judge gate: synthetic-vs-real detection ≤65%.

### B — Caller voice naturalness
- B1 Wire `variant_for_trial()` per TURN (paraphrase rotation), was built
  unwired.
- B2 Kill flat Chirp3 voice on barge-in conditions → `hi-in-natural-f`
  streamed Gemini-TTS (`consumer.py`; streaming exists since n5.x).
- B3 Acoustic fillers: delivery cues ("say um softly, trailing") replacing
  clean-text tokens.
- B4 Pause/breath cues: punctuation-level pause markers + pre-entity recall
  slowdowns (text-cue approach; sample-splicing deferred).
- B5 DEFERRED (needs cost sign-off): second-Live-session renderer prototype.

### C — Noise scene realism
- C1 Defaults flip: alias `noise` → `noise-cafe-6db`; ladder first in UI
  order (ids preserved).
- C2 Event-driven beds: extract highest-crest bursts from committed real
  recordings, schedule seeded Poisson events over leveled base; ≥8 min
  non-repeating stitch; **F2 requirement: close events momentarily within a
  few dB of speech RMS** (VAD-provocative).
- C3 Near-field bed processing (presence shelf + pre-delay) + voice IR
  convolution per environment (synthesized matched IRs; wet mix 10–30%
  seeded = proximity persona).
- C4 Micro-events: pickup transient at start; handling rustle/cough/lip-smack
  at low seeded probability (uphill only).

### D — Interaction realism
- D1 Trace-builder prices backchannels: excluded from turn indexing,
  reported separately → enables flip.
- D2 Brain reacts to `[unintelligible]` with natural repeat-requests.
- D3 Master leg-balance: trim user/agent RMS delta into ±1.5 dB band
  (bounded ±6 dB gain) during conversation.wav generation.

### F — Behavioral coupling (the "never interrupted" fix)
- F1 SNR-conditioned interruptions: `severity = clamp((15−snr_db)/15, 0, 1)`;
  effective spontaneous prob = clamp(base × (0.5 + 2.5·severity), 0, 0.35);
  impatient stacks ×1.5. Hard-coded (comparability) per decision.
- F2 folded into C2 above.
- F3 Backchannels ON by default (after D1).
- F4 Struggle-mode brain: under active noise, talk-over tendency, impatient
  repeats ("hello? sun rahe ho?"), pushes through — decision-tree-safe.
- F5 Gate: interruption density must increase monotonically down the SNR
  ladder (clean < cafe-6 < street-4 < crowd-3).

### G — EVA-Bench parity additions
- G1 `VolumeFluctuationStage`: slow seeded random gain wander ±3 dB on the
  degraded connection path (behind `DegradationSpec.volume_fluctuation`).
- G2 Persona-behavior coupling presets: `aggressive-impatient` (fast gaps,
  high interrupt prob, frustration style), `elderly-slow` (long think
  pauses, explicit ask-repeat behavior), `forgetful-disorganized` (higher
  false-start/correction rate) — coupled across brain prompt + policy
  params + TTS style, one persona id each.
- G3 `scripts/variance_decomposition.py`: scenario / model×scenario /
  residual variance split from run scores (method-of-moments mixed-model
  estimate) + recommended-k output (paper H.1/H.2 technique).
- G4 Trace-builder interruption tag audit: emit all four variants incl.
  `[speaker likely cut itself off]`; unit-test the full tag set.
- G5 OPTIONAL asset-gated: source 3 more CC0 environments (airport,
  construction, baby). Skipped this release unless assets land.

## Boundaries
- B5 and G5 out of scope this release. Existing perturbation ids preserved;
  only alias target + display order change (bench was reset — no history).
- All changes replay-safe: legacy fixtures byte-deterministic (Phase 5.7).

## Pinned cross-agent contracts
```python
# policy.py
TurnPolicy(..., noise_severity: float = 0.0)   # 0..1, scales F1 probability + tails
# brain.py
SimulatorBrain(..., noise_severity: float | None = None)  # None=off; >0 ⇒ struggle section + repeat rules
# disfluency.py
humanize(text, rng, *, intensity=1.0, acoustic_cues=False)
# schemas (eval_schemas.perturbation)
NoiseSpec.dynamic_events: bool = False
DegradationSpec.volume_fluctuation: bool = False
# audiobus.perturb.chain_and_directives honors both flags (seeded, deterministic)
# audiobus.recorder: leg-balance trim in _generate_master (D3)
# eval_metrics: trace builder ignores backchannel utterances for turn
#   indexing (D1); exposes interruption_density(events) helper (F5);
#   full interruption tag set (G4)
# orchestrator.resolvers: alias flips + ladder-first ordering (C1)
# orchestrator.consumer: barge-in conditions use hi-in-natural-f (B2)
# worker.py: severity computed from spec.perturbation.noise.snr_db; passes
#   noise_severity to TurnPolicy + SimulatorBrain; variant_for_trial rotated
#   per turn; TrialSpec.enable_backchannels default True (D1/F3)
```

## Execution
Wave 1 — 4 parallel subagents (strict ownership):
1. SCENE: libs/audiobus/perturb.py + libs/schemas (C2,C3,C4,G1) + tests
2. METRICS: libs/metrics + scripts/realism_kpis.py + abx_study.py +
   variance_decomposition.py (A1,A3,D1,F5,G3,G4) + tests
3. CALLER: trial-worker simulator/{brain,policy,disfluency}.py +
   tts/registry.py (B3,B4,D2,F1-policy-side,F4,G2) + tests
4. WIRE: trial-worker/worker.py + orchestrator/{consumer,resolvers}.py
   (B1,B2,C1,D3-wiring,F1-wiring,F3-flip) + tests

Wave 2 — coordinator integration: ruff + full pytest + fixture regen if
needed + web preset-order check.

Wave 3 — release: bump v0.10.0 in cloudbuild.yaml → `gcloud builds submit`
→ roll all services → smoke `/health`, `/runs` → status.md entry → user UAT.

Acceptance gates
1. Workspace tests green; replay determinism holds on legacy fixtures.
2. KPI script runs on any artifacts dir without error.
3. Deployed revisions healthy on v0.10.0; user performs UAT listening test.
