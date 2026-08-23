# Realism Fix Plan — v0.9.0 "deployment-faithful playback & human caller"

Status: **approved plan of record** for the v0.9.0 realism release.
Author: coordinator (ox-alpha), 2026-08-22.
Driven by a full-path audit of the audio bus, simulator, recorder and web
transport. Every claim below was verified against code (file:line refs in the
findings summary, §0).

---

## 0. Validated findings (what is broken and why)

### A. The "cut/paste" playback feel — CONFIRMED
The web player is innocent: v2 bundles play `conversation.wav` as one
unmanipulated stream (`TrialDrilldown.tsx` mixBuffer path; `Transport.ts`
skipSilences is a no-op). The splice feel is produced at recording time:

| # | Finding | Evidence |
|---|---------|----------|
| A1 | Agent leg is raw Live-API PCM direct-inject; user leg is fully scene-processed → two different "worlds" on one master | `session.py:217-219`; chain only uphill (`perturb.py:481-498`) |
| A2 | `agent.wav` assembled by quantum placement + `write_silence` gap-fill; flush cuts mid-audio | `recorder.py:173-193` |
| A3 | Strict half-duplex butt-splices: policy speaks only after `agent_speech_end` + uniform gap; overlap only when scripted | `policy.py:143-145`; `worker.py:803-822` |
| A4 | Fabricated stereo image (fixed 0.68/0.34 matrix) that no real call capture has | `recorder.py:195-245` |
| A5 | Digital-black silences in clean runs (agent lane zeros; user lane −60 dBFS *white* hiss) | `perturb.py:176` |
| A6 | Grid catch-up compresses stall time in `user.wav` while agent positions stay wall-clock → cross-channel drift | `mic.py:224-240` vs `recorder.py:173-185` |
| A7 | No acoustic echo (agent voice never leaks into uplink); no downlink channel model at all | spec §11 is uphill-only |

### B. Robotic conversation — CONFIRMED
| # | Finding | Evidence |
|---|---------|----------|
| B1 | Brain temperature 0.0 → deterministic phrasing | `brain.py:31` |
| B2 | One polished utterance per turn; no fillers/false starts/self-corrections; HARD RULES force hyper-precise delivery | `brain.py:72-88` |
| B3 | Metronomic uniform turn gaps in narrow bands | `policy.py:28-32` |
| B4 | Robot entity spelling `"A B C 1 2 3"` forced everywhere | `brain.py:97-118` |
| B5 | Per-turn TTS re-synthesis resets prosody/loudness; identical style prefix every turn; Chirp3 path has zero style support | `gemini_tts.py:66-70`, `chirp3.py` |
| B6 | Zero backchannels; interruptions only via scripted `BargeInSpec` | `worker.py:803-822` |
| B7 | Caller is noise-immune: brain reads clean `output_transcription`, never mishears even at 0 dB SNR | `worker.py:359-360,659` |
| B8 | Same voice + same bed segment rewound to sample 0 every trial | `perturb.py:272-273` |

### C. Noise scene "close-mic caller, feeble world" — CONFIRMED
| # | Finding | Evidence |
|---|---------|----------|
| C1 | SNR anchored to fixed −20 dBFS speech ref; default presets at 10 dB put beds at −30 dBFS RMS — far quieter than real cafés/streets at a phone mic (≈0…+5 dB) | `perturb.py:39,258-260`; `resolvers.py:49-76` |
| C2 | AGC pins every utterance to exactly −20 dBFS → constant proximity, level ramps at onsets | `perturb.py:97-126` |
| C3 | **Lombard effect acoustically cancelled**: AGC sits FIRST and renormalizes the "speak louder" TTS output before noise mixing → SNR invariant to vocal effort | `worker.py:377-388` + chain order `perturb.py:481-484` |
| C4 | No shared reverberant space: voice gets 3 sparse taps; bed bypasses room entirely; dry close-mic TTS vs distant-room ambience recordings | `perturb.py:132-159` |
| C5 | Comfort floor is white gaussian hiss, not room tone; mic band 90 Hz–7 kHz wideband; drops punch digital-zero holes instead of PLC | `perturb.py:165-202,338-360` |

---

## 1. Design decisions (binding for all workstreams)

D-AGC. **Single-channel AGC moves AFTER NoiseStage** (like a real phone:
one AGC over voice+noise). Consequences handled:
- The old pre-noise AGC is deleted from the default chain. Its speech-level
  pinning disappears → per-voice loudness variance survives upstream (real)
  and Lombard effort now raises effective SNR (fixes C3).
- Post-noise AGC needs a **noise-floor-adaptive gate** (fixed −45 dBFS gate
  would chase the bed). Implement `NoiseFloorTracker`: slow min-tracking RMS
  with ~2 s release; gate = floor + 6 dB; adaptation ±0.5 dB/chunk bounded
  ±12 dB (unchanged).
- Bed gain stays computed ONCE against the nominal −20 dBFS reference
  (`SPEECH_REF_RMS_DEFAULT`). It must NOT track measured TTS loudness —
  tracking would re-cancel Lombard.

D-SNR. Existing preset ids/levels are kept for run-to-run comparability
(`noise-cafe-10db` etc.). NEW realistic ladder added alongside:
`noise-cafe-6db`, `noise-street-4db`, `noise-traffic-in-4db`,
`noise-crowd-3db`. Docs call out that ≤6 dB conditions are the
realism-critical ones.

D-BACKCHANNEL / D-MISHEAR flags. Two new behavior axes ship behind
`TrialSpec` flags so metrics can't silently shift:
- `enable_backchannels: bool = False` (flip on after trace-builder ack)
- `caller_mishears: bool = True` when a noise condition is active (affects
  ONLY simulator input text, never artifacts/judges' inputs).

D-BARGEIN. Spontaneous barge-ins are persona-driven and ON by default
(impatient ≈0.15/turn, default ≈0.05) merged with any scripted spec
(max of the two probabilities). Turn-Taking already prices user interrupts.

D-MASTER. `conversation.wav` becomes **mono** dual-leg sum
(user_post_chain + agent_heard), matching a real single-point call capture.
The stereo matrix is retained behind a recorder flag for anyone who wants it.
`format_version` bumps 2→3; manifest gains keys, removes none.

D-DRY. New `user_dry.wav` records the PRE-chain uplink (TTS truth) for A/B
listening; judged channels unchanged.

D-ECHO. Acoustic echo returns as an uphill chain stage fed by a ring buffer
of played agent quanta: `EchoStage.push_agent(pcm24k_resampled_to_16k)`;
transform mixes delayed copy at −28 dB with 40–120 ms seeded jitter. Lives in
`downlink.py` (W2 owns the file), worker wires the feed (W4).

D-GAPS. Turn gaps become log-normal within persona bands + 5% think-pauses
(2–4 s) + occasional <100 ms fast responses. `next_gap_ms()` signature
unchanged.

D-DISFLUENCY. Text-level humanization BEFORE TTS, deterministic per
(trial_seed, turn_index): filler prefixes ~8%, false-start repeats ~5%,
mid-utterance hesitation ~6%; never corrupts entities/numbers/decision words.

D-ENTITY. Char-by-char reading becomes grouped ("AB12CD" → letters spaced,
digits grouped in pairs, comma breath points); NATO alphabet hint at p≈0.15.
Judge-visible correctness preserved (same characters spoken).

---

## 2. Workstreams, file ownership (STRICT), and contracts

Parallel subagents MUST NOT touch files outside their list. Cross-agent
integration happens in wave 2 by the coordinator.

### W1 — Uphill acoustic chain (`libs/audiobus`)
Files: `src/audiobus/perturb.py`, `tests/test_perturbations.py`,
`tests/test_perturb.py`.
1. Reorder `chain_and_directives`: Room(voice) → Noise(fixed bed) →
   AGC(single-channel, floor-adaptive gate) → MicChannel → degradation.
2. `NoiseFloorTracker` + AGC gate rework (see D-AGC).
3. `MicChannelStage(band="telephony"|"wideband")` — telephony default
   (300–3400 Hz 4th-order); comfort floor becomes low-passed room-tone
   shaped noise (−60 dBFS).
4. `DropStage` PLC: dropped chunk → previous chunk repeated with 50%/drop
   decay (G.711-style approximation), not zeros.
5. `NoiseStage(start_offset_samples=...)`; builder seeds offset from
   `spec.seed` (per-trial bed phase, fixes B8 half).
6. `RoomStage(environment: str|None)` — per-environment tap sets/decay
   (cafe/street/office/traffic-india/crowd-chatter/default) when the noise
   spec names a known bed; deterministic.
7. Keep `build_chain`/`chain_and_directives` signatures; scene stages still
   wrap clean runs. Update all affected tests; add SNR-measurement test
   proving Lombard invariance is gone (louder TTS ⇒ higher post-mix SNR).

### W2 — Downlink scene + recording masters (`libs/audiobus`)
Files: `src/audiobus/downlink.py` (NEW), `src/audiobus/recorder.py`,
`src/audiobus/mic.py`, `tests/test_downlink.py` (NEW),
`tests/test_recorder.py`, `tests/test_mic.py`, `tests/test_integration_replay.py`.
Contracts exported (W4 consumes exactly these):
```python
def make_downlink_renderer(seed: int) -> Callable[[bytes], bytes]
    # 24 kHz agent PCM -> caller-heard rendering (telephony band,
    # earpiece/speaker gain, faint room). Deterministic per seed.

class EchoStage:  # uphill chain stage
    def __init__(self, sample_rate: int = 16_000, seed: int = 0) -> None
    def push_agent(self, pcm_16k: bytes) -> None   # worker feeds played quanta
    def transform(self, chunk: bytes) -> bytes     # standard stage protocol
    def reset(self) -> None
```
1. `make_downlink_renderer` per contract.
2. `EchoStage` per contract (−28 dB, 40–120 ms jittered delay, ring buffer).
3. Recorder: `downlink_transform: Callable[[bytes], bytes] | None` ctor arg;
   raw model audio still lands in `agent.wav`; NEW `agent_heard.wav` gets
   rendered audio; mono master = user + agent_heard (stereo matrix behind
   `stereo_master: bool = False`); `format_version: 3`; manifest adds
   `agent_heard` channel entry (+ keeps everything else).
4. Recorder: new `user_dry.wav` via `record_user_dry(pcm)`; manifest entry.
5. `record_user` wall-clock honesty: pad silence up to
   `clock.now_ms() - start_time_ms - position_ms` when the grid fell behind
   (kills A6 drift); emit nothing extra (events unchanged).
6. MicStream: optional `on_raw: Callable[[bytes], None]` ctor callback fired
   with the PRE-chain chunk (worker uses it for `user_dry`).
7. Update integration replay test for the new artifacts.

### W3 — Simulator humanity (`services/trial-worker`)
Files: `src/trial_worker/simulator/brain.py`, `simulator/policy.py`,
`simulator/disfluency.py` (NEW), `tts/registry.py`,
`tests/test_sim_brain.py`, `tests/test_sim_policy.py`,
`tests/test_tts.py` (registry parts only).
Contracts exported (W4 consumes exactly these):
```python
# disfluency.py
def humanize(text: str, rng: random.Random, *, intensity: float = 1.0) -> str

# policy.py (new kwargs, defaults keep old behavior unless set)
TurnPolicy(..., think_pause_prob: float = 0.05,
           fast_response_prob: float = 0.10,
           spontaneous_barge_in_prob: float = 0.0)
class BackchannelPolicy:
    def __init__(self, rng: random.Random, prob: float = 0.0) -> None
    def maybe(self) -> str | None   # short backchannel token or None
```
1. Brain temperature default 0.0 → 0.7 (ctor override stays); prompt gains a
   natural-speech section (vary phrasing, short sentences, occasional
   fillers) appended AFTER the HARD RULES so metric rules keep precedence.
2. `disfluency.humanize` per contract with protected-token guard
   (entities/digits/yes-no untouched).
3. Entity naturalization in `_tts_safe_entity`/`_normalize_entity_mentions`
   per D-ENTITY.
4. Policy: log-normal gap draw clipped to persona band + think/fast probs +
   `spontaneous_barge_in_prob` slot merged by worker with scripted hook;
   `BackchannelPolicy` per contract.
5. Registry: +2 voices (en-in-f conversational, en-elderly-m), per-trial
   pace/style jitter helper `VoiceRegistry.variant_for_trial(profile, seed)`
   returning a dataclasses.replace'd profile (±8% pace hint where the
   provider supports it; Gemini path varies style wording deterministically).

### W4 — Worker wiring + perception + presets (`services/trial-worker`, `services/orchestrator`)
Files: `src/trial_worker/worker.py`, `simulator/perception.py` (NEW),
`fakes.py` (only if a test fake needs the new ctors),
`tests/test_worker.py`, `tests/test_worker_perturb.py`,
`services/orchestrator/src/orchestrator/resolvers.py`,
`services/orchestrator/tests/` (resolver tests).
1. `TrialSpec` gains `enable_backchannels: bool = False`,
   `caller_mishears: bool = True`.
2. Wire `humanize()` into `_prepare_reply` (seeded per trial+turn).
3. Wire `PerceptionFilter(snr_db, seed).degrade(agent_said)` into the
   transcript handoff when `spec.perturbation.noise` exists and
   `caller_mishears`; module implements word-drop/garble/"[unintelligible]"
   markers scaled by SNR (<15 dB active), deterministic.
4. Echo: build `EchoStage`, append to chain after `chain_and_directives`,
   feed `push_agent` from the playout `on_quantum` lambda (resample 24k→16k
   via `uplink.resample_to_16k`).
5. Downlink: pass `make_downlink_renderer(spec.seed)` into `TrialRecorder`;
   wire `mic.on_raw` → `recorder.record_user_dry`.
6. Backchannels: when flag on, schedule during agent playout via
   `BackchannelPolicy`; speak through `mic.speak` without touching
   turn_index; emit `user_backchannel` bus event.
7. Spontaneous barge-in: merge persona-driven prob with scripted hook
   (max-rule) into the existing `barge_in_hook` plumbing.
8. Resolvers: ADD the D-SNR realistic ladder presets (do not change existing
   ids/levels); surface in run-designer mapping if the file drives it.

### W5 — Integration & verification (coordinator, after wave 1)
- ruff check/format; FULL workspace pytest green.
- Web compat sweep for `format_version: 3` + mono master
  (`web/src/lib/artifacts.ts`, `align.ts`, drilldown) — patch as needed.
- Synthetic end-to-end sanity: fakes-driven trial producing artifacts;
  assert measured SNR in mixed region ≈ requested ±1.5 dB; master mono;
  `user_dry` present; echo visible in clean-condition uplink spectrum.

### W6 — Release & deploy (coordinator)
1. Version bump → `v0.9.0` in `cloudbuild.yaml` (all 4 images).
2. Build+push api/orchestrator/scenario-gen/web using `credentials.json`
   (SA auth; key NEVER printed/committed — gitignored as of this plan).
3. `terraform -chdir=infra apply -var enable_services=true -var image_tag=v0.9.0`.
4. Smoke: API `/health` 200, orchestrator Ready, revision serving
   `v0.9.0`; append status.md release entry.

---

## 3. Acceptance criteria (release gate)

1. Full pytest workspace green; ruff clean.
2. Clean-condition trial recording contains: continuous room tone (no
   digital black), audible echo residue under user turns, mono master.
3. Noise-condition trial at `noise-cafe-6db`: measured mix SNR 6±1.5 dB;
   Lombard style prompt measurably raises mix SNR vs neutral prompt.
4. Two same-seed trials differ in bed phase; two different trials do not
   start from bed sample 0 identically.
5. Backchannel/mishear flags default-safe: OFF/ON respectively, metrics
   replay byte-deterministic on legacy fixtures (Phase 5.7 property holds).
6. Deployed revisions healthy on v0.9.0; nightly smoke script passes.

## 4. Explicit non-goals (this release)

- True per-environment IR convolution (RoomStage taps approximate it).
- Streaming Chirp3 style control (vendor limitation).
- Caller-side STT-based mishearing (text corruption proxy instead).
- Trace-builder changes to price backchannels (flag stays off until then).
