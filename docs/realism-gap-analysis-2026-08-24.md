# Real-World Conversation Realism: Gap Analysis & Attack Plan

**Date:** 2026-08-24
**Scope:** EVA-Bench paper (arXiv 2605.13841v2) re-read, adversarial audit of the v0.8.5 capture/playback chain, coverage audit of the Stage 1 remediation on `origin/main`, and a ~120-phenomenon research sweep of real phone/in-person conversation (telephony, acoustics, speech production, conversation dynamics, corpora, simulation techniques, edge cases).
**Thesis under test:** "The playback we provide is synthetically a cut-paste copy… not even 1% close to real-world communication provided as transparently as it happened. Logical flaws are more than technical errors."
**Verdict:** The playback is *not* cut-paste at the channel level in the current tree — but the thesis is directionally correct: the dominant problems are logical/architectural, not technical, and every replay currently demoable *is* a heuristic reconstruction because all committed artifact bundles predate the v0.8 recorder.

---

## 1. The paper, and the blind spots we inherited

EVA-Bench: bot-to-bot audio benchmark; 213 enterprise scenarios; validation-gated simulator (behavioral-fidelity LLM judge + speech-fidelity LALM judge; ~12% trial regeneration); EVA-A (task completion = SHA-256 DB hash = 1.0, faithfulness ≥ 0.5, speech fidelity ≥ 0.95); EVA-X (turn-taking ≥ 0.8, progression ≥ 0.5, conciseness ≥ 0.5); pass@1 / pass@k / pass^k.

Key findings: no evaluated system exceeds 0.5 on both EVA-A and EVA-X pass@1; turn-taking stratifies by architecture (S2S 0.82–0.83, cascade 0.28–0.58); median pass@k − pass^k gap 0.44 (single-trial evals overstate reliability); combined accent+noise costs cascades a mean 19 points of task completion while S2S stays within 5; key-entity transcription accuracy correlates r = 0.93 with cascade task completion.

**Limitations the paper itself declares — all inherited by this platform:**

- Simulator is a high-quality STT→LLM→TTS pipeline that "may under-represent natural disfluencies."
- "The simulator does not systematically generate interruptions."
- Perturbations: one accent (French), one noise bed (coffee shop), μ-law conversion. No packet loss, echo, delay, reverb, or device DSP.
- **No perceptual validation of simulator realism exists in the paper.** No ABX, no MOS, no annotator feedback on audio naturalness. The validation gate checks *content* fidelity ("did the simulator say the right things"), never *acoustic* fidelity ("does this sound like a human on a phone"). The "not even 1% close" intuition is the paper's unexamined assumption, faithfully reproduced.

---

## 2. Playback audit (v0.8.5 working tree): what the reviewer actually hears

Full trace: TTS 16 kHz PCM → AGC/Room/Noise/MicChannel/μ-law/Drop/Jitter chain → 20 ms-grid `MicStream` → `record_user` then send (`worker.py:393-399`) on the uplink; playout-quantum capture on the downlink; `conversation.wav` stereo mix for replay.

**What is faithful:** `user.wav` (v2) is a gapless, byte-faithful copy of the post-chain stream, including the continuous noise bed under agent turns and silences. Verified acoustically on `artifacts/live-pert-combined/user.wav`: 0.11% zero samples, no zero run > 0.5 s, RMS 800–1100 in every non-speech window. The gap-fill-dicing fabrication of the pre-v0.8 era does not exist in current capture code.

**Findings (severity-ordered):**

| # | Severity | Finding |
|---|----------|---------|
| 1 | logical-flaw | **`conversation.wav` collapses two incompatible perspectives into a fabricated third.** It sums the *model's ear* (degraded user leg) with the *caller's ear* (pristine 24 kHz agent leg) at 0.68/0.34 stereo weights (`recorder.py:195-245`). No microphone anywhere could record this: the caller never heard their own voice μ-law-degraded; the model never heard the agent at all. Code claims "what a call recorder in the room would capture" (`recorder.py:202-204`); UI claims the top lane is "what the caller said" (`TrialDrilldown.tsx:454-456`). Both false. Transport prefers this mix whenever it decodes (`Transport.ts:126-135`). |
| 2 | logical-flaw | **Server VAD yields and trial-deadline cuts render as "Caller barged in."** `timeline.ts:69-71` assumes bus `interrupted` events come only from scripted barge-ins; false — `session.py:236-238` flushes on *any* Live-API server interruption (noise tripping server VAD), and `worker.py:436-437` flushes at the trial deadline. The 1 s dedupe window (`timeline.ts:343-349`) suppresses the honest `model_yield` marker whenever a bus cut exists nearby. |
| 3 | already-fixed-upstream | **All committed artifact bundles are legacy; every currently possible replay is a reconstruction.** `live-trial-5`/`live-pert-combined` manifests lack `format_version`/`timeline_origin_ms`; user WAVs are 2.3 s / 17.1 s shorter than bus time; `live-trial-5` is 54.5% digital zeros with a 22.7 s zero run. The player rebuilds placement via the 4-tier heuristic chain (`align.ts:228-288`), inserting silence where the model heard continuous bed (admitted anchor error ~600 ms). |
| 4 | fidelity-gap | **`user.wav` is recorded-before-send, not proof of receipt.** Records first, then best-effort send; send exceptions swallowed during reconnects (`mic.py:230-239`); no send-replay across reconnects by design (`session.py:22-31`). Audio pushed into a dead socket is permanently recorded as "heard." Trials carry only a boolean `resumed`. |
| 5 | fidelity-gap | **The model's downlink emission is never captured.** `agent.wav` records only quanta that finished playing; flushed bytes are discarded (only played/unplayed ms survive, `playout.py:186-193`). The UI's hatched "audio the model generated but nobody ever heard" region (`TrialDrilldown.tsx:455-456`) contains no audio and never can. Downlink socket arrival times unlogged → burst-vs-realtime generation behavior invisible. |
| 6 | logical-flaw | **Barge-in replay matches neither party's experience.** Reviewer hears degraded caller speech over pristine agent audio; the caller actually heard their own clean voice plus a phone-channel agent; the model heard degraded caller speech over nothing. The 2 s backstop cut is bench behavior, indistinguishable in the player from a server yield. |
| 7 | fidelity-gap | **Asymmetric channel: the agent is always studio-quality.** The perturbation chain is uplink-only in this tree (`perturb.py:458-508`). No phone caller could ever hear this; judges score pristine agent audio and systematically overrate the customer experience. The 0.68+0.34=1.02 mix can also clip summed peaks. |
| 8 | fidelity-gap | Underruns are audible (v2 gap-fills the WAV) but invisible in the UI, and painted agent segments span `played_ms` only — a starved utterance paints shorter than its audible span (`timeline.ts:222-253`); legacy slice math ignores starvation entirely (`Transport.ts:146-150`). Latent (all repo bundles have `starved_ms=0`). |
| 9 | fidelity-gap | **Synthetic jitter recorded as timing truth; real jitter never measured.** `JitterStage` is an honest byte-level store-and-forward approximation (`perturb.py:363-402`), recorded at nominal grid positions, while genuine websocket transport jitter — the thing that actually affected the model's VAD — is absent from all artifacts in both directions. |
| 10 | fidelity-gap | **Inter-turn dead air is real bus time but fabricated conversational behavior.** `live-trial-5`: ~7.7 s of dead air after the sim brain finished = TTS synthesis + 750 ms prefill, presented as the caller's natural cadence. Only sim-brain spans are painted; TTS latency is indistinguishable from deliberate silence. |
| 11 | cosmetic | Transcript rows are repositioned by Dice-similarity heuristics to times the model had not yet produced them (`timeline.ts:412-533`); no confidence indicator on reassignment. |
| 12 | cosmetic | Close-time zero padding writes digital black into both channel records (`recorder.py:256-266`) — in a noise condition, the bed audibly hard-cuts to nothing at the trial tail, inside the channel documented as "exactly the PCM the model heard." |

---

## 3. The five logical flaws that matter more than any perturbation list

**Flaw 1 — The perception loop is open where reality closes it.** Perturbations are applied *after* caller speech generation; the caller perceives via a clean text transcript (upstream `perception.py` declares real caller-side STT a non-goal). The caller never mishears, never Lombards against noise it experienced, never initiates "can you hear me?" repair from actual degradation. Humans detect fake calls primarily by the *absence of these reactions*, not by noise texture. Every repair/adaptation phenomenon in §5 is architecturally unreachable until the caller hears the (degraded) downlink.

**Flaw 2 — Conversation time is pipeline time.** Human floor-transfer offsets: modal gap ~200 ms, median 110–130 ms, ~20–40% of transitions begin in slight overlap, <5% of the speech stream is simultaneous (Levinson & Torreira 2015 on Switchboard; Heldner & Edlund 2010). Bench: 7.7 s machine-latency gaps presented as caller cadence. The agent is scored on turn-taking against a partner whose timing is a pipeline artifact — off by an order of magnitude — and an agent policy tuned on this bench learns that 8-second customer silences are normal. Barge-in/backchannel opportunities never arise naturally (spontaneous prob = 0.0), so interruption metrics measure the harness preset, not emergent dynamics.

**Flaw 3 — End-of-turn detection is untested by construction.** TTS utterances end crisply into silence or a clean bed. Real turn ends: amplitude trail-offs dropping final words 10–15 dB (often below the noise floor), level-pitch holds, fillers announcing delay, mid-turn pauses >1 s (Campione & Véronis's long-pause class exists *only* in spontaneous speech). Bench turn boundaries are cleaner than any real call → EOT/latency scores are systematically optimistic and will not transfer.

**Flaw 4 — Realism has no falsifiable target.** `scripts/realism_kpis.py` (origin/main) computes 7 statistics with **zero numeric thresholds**; the only codified gate — F5 interruption-density monotonicity (`interruptions.py:14-16`) — gates a variable the harness itself sets via presets: circular by construction. The correct targets are published and free (see §7 table) but none are wired into CI. "More realistic" is currently an untestable claim. The intended v0.10 targets (~170 wpm, fillers 2–6%, overlaps 5–15%, log-normal gap median ~250 ms) exist only as plan prose.

**Flaw 5 — Circularity and broken pairing.**
- Gemini judges Gemini; the native caller is gemini-live evaluating gemini-live; the interim ABX gate is a Gemini LLM judging realism. Two instances of the same model can entrain into dialogs that score smooth precisely because both sides share the same non-human policies. (The design-history README itself declares the v0.11.10 qualification invalid: k=1, correlated same-family self-review, no human corroboration.)
- The common-random-numbers "seeded chaos" pairing claim fails where it matters: perturbation-stage state (jitter hold, drops) evolves conditionally on model-dependent chunk timing; barge-in commits depend on when the model speaks; reconnects silently drop sends. Paired-seed comparisons are not actually paired; robustness deltas partially measure harness delivery reliability.
- As the caller becomes reactive (the goal), `perturbdelta.py`'s attribution of score changes to the perturbation alone collapses — the caller's adaptive response is a mediator. Requires frozen-caller control arms or a mediation design; currently unreconciled.
- Scripted-checkpoint control vs realism is an unacknowledged tension: the state machine serializes the floor, structurally forbidding collaborative completions, choral goodbyes, terminal overlap, and simultaneous starts. Legitimate trade — but it must be an explicit two-suite split (deterministic scored suite vs realism suite), not an unstated compromise.

---

## 4. What Stage 1 on `origin/main` already covers

The remediation (merge `bc82c1f`, 43 commits) is a serious realism upgrade. Verified in code:

- **Native Live caller** (`live_native.py`, 1,794 lines): isolated second Live session (`gemini-live-2.5-flash-native-audio`); hears only completed caller-heard playout quanta through the downlink renderer (fixes the pre-remediation causal violation — the caller can no longer react to unheard words); controlled mode (explicit ActivityStart/End) and naturalistic mode (auto VAD, 80 ms prefix / 400 ms silence); quarantined audio release with transcript+duration plausibility checks; harness-owned state machine authorizes every scenario condition from playout-gated evidence, never model claims; bounded recovery (max 3 retries), fail-closed infra errors → regeneration, never scored agent failures.
- **Causal double-talk barge-in**: caller genuinely overlaps still-playing agent audio; commit requires caller audio reaching `MicStream` while `tap.is_playing`; the model gets 2,000 ms to yield before the bench cuts. **But spontaneous barge-ins are zeroed by default** ("clean means no hidden behavioral perturbation") — interruptions exist only as explicit presets.
- **Disfluency injection** (`disfluency.py`): seeded, entity-protected; fillers 8%/turn, false starts 5%, mid-utterance hesitations 6%, acoustic-cue mode under noise. **Legacy TTS path only — the native caller gets none** (relies on the Live model's own delivery).
- **Dual-leg scenes**: downlink renderer (300–3400 Hz, −6 dB, room tone) producing `agent_heard.wav`; `EchoStage` (−28 dB, 40–120 ms; excluded from clean cells after causing false self-barge-ins); uplink Room (synthesized matched IRs, RT60 0.3–0.6 s) → Noise (fixed-reference SNR, dynamic events: 8-min non-repeating stitch, Poisson crest bursts) → AGC-after-noise (Lombard survives) → MicChannel → μ-law → drops with G.711-PLC repetition concealment → jitter → ±3 dB OU wander; recorder v3 (`user_dry.wav`, `agent_heard.wav`, MONO master, rebase/seal).
- **Measurement scaffolding**: `realism_kpis.py` (7 stats, no targets), `interruptions.py` (yields/barge-ins/backchannels separated), `abx_study.py` (blind human sheet + interim LLM judge; ≤65% gate documented, not enforced; **no real-call corpus and no human study exist in-repo**).

**Declared out of scope upstream:** real caller-side STT; measured (vs synthesized) IRs; >5 noise environments; naturalistic mode as headline; preview Live models; and the v2 plan's own list of nine things a Live caller does not fix by itself (determinism, reproducibility, capture perspective, ambience/channel/echo, drift, same-family bias, cost…). Also noted: the v0.10 pinned "leg-balance trim" contract is absent from the origin/main recorder — plain clipped sum instead; unresolved whether dropped deliberately.

**Implication:** syncing to `origin/main` is the prerequisite for nearly everything in §7 — the downlink renderer, echo, recorder v3, native caller, and evidence gating are the foundation the attack plan builds on.

---

## 5. Real-world phenomena map

Legend: ✔ = implemented upstream (origin/main) · ◐ = partial · ✗ = uncovered anywhere. Local v0.8.5 covers strictly less than upstream in every row.

### 5.1 Telephony & network physics

| Phenomenon | Parameters | Status |
|---|---|---|
| Narrowband bandpass + codec coloration | 300–3400 Hz; G.711 μ-law; AMR-NB 4.75–12.2 kbit/s; /s/–/f/, /p/–/t/ confusions on spelled entities | ◐ (μ-law + telephony band; no AMR/EVS) |
| Mid-call codec renegotiation (HD→NB collapse) | EVS/AMR-WB → NB at gateways/SRVCC; 50–150 ms glitch at switch; in-band bitrate swings every 20 ms frame | ✗ |
| Bursty packet loss + PLC artifacts | Gilbert-Elliott: mean 0.1–1.6%, within-burst 20–30%, bursts to 1 s; PLC pitch-repetition "warble" then fade | ◐ (drops + repetition concealment; not burst-structured, no real trace replay) |
| Jitter-buffer time-warping | NetEQ accelerate/expand; 2–3% cumulative shortening even nominal; buffers add 30–200 ms | ✗ (byte-level one-chunk hold only) |
| One-way delay breaking turn-taking | G.114: <150 ms transparent, >400 ms unacceptable; double-starts and collisions | ✗ |
| AEC half-duplex clipping during double-talk | Softer direction attenuated 15–40 dB, 20–50 ms attack (clips word onsets) | ✗ |
| Hybrid/line talker echo | ERL ~12–21 dB typical; annoyance = f(level, delay) per G.131 | ◐ (EchoStage uplink leak; no agent-side echo of own voice) |
| DTX / comfort-noise pumping | SID frames; noise pumps between real bed (speech) and CNG (silence) | ✗ |
| AGC pumping, noise-suppression musical noise / eaten consonants | RNNoise/WebRTC-NS class artifacts; stacked gating truncates soft word-endings | ✗ |
| Handover gaps, radio-driven quality swings | 20–100 ms intra-LTE gaps; ~300 ms SRVCC + codec downgrade | ✗ |
| Dropped call + redial/resumption episode | escalating impairment → dead socket → callback "we got cut off, I was in the middle of…" | ✗ |
| One-way audio failure | ~1 in 100 calls; can begin mid-call after NAT mapping expiry; "if you can hear me, call me back" | ✗ |
| DTMF leakage, call-waiting beeps, hold music | 440 Hz/300 ms beeps every 10 s with path mute; G.729-mangled looped music | ✗ |
| "Can you hear me?" repair loops under degradation | preference hierarchy: hearing-problem first; open-class initiators near-universal | ✗ (unreachable while perception loop open) |

### 5.2 Acoustic environment

| Phenomenon | Parameters | Status |
|---|---|---|
| Scene-conditioned SNR distributions | Real-life median ~+5 dB in babble (Smeds 2015); only 4–14% of situations negative SNR | ◐ (fixed per-condition SNR presets) |
| Non-stationary transients | door slam / siren / bark / baby cry; Poisson 0.5–3/min at 0 to +15 dB re: speech | ◐ (crest-burst replay from bed; no event classes) |
| Intelligible competing speech (informational masking) | single background talker ≠ babble; non-monotonic below 0 dB SNR (Brungart 2001) | ✗ |
| Lombard — static signature | +0.3–0.6 dB/dB above ~45 dBA, saturating +10–15 dB; F0 +10–20 Hz; tilt flattening at 2–4 kHz | ◐ (prompt-level "speak louder"; AGC ordering preserves it) |
| Lombard — dynamics | ~150–300 ms onset, continuous tracking, post-offset relaxation, mid-utterance | ✗ |
| Wind on MEMS mics | f^−7/3 below ~1.2 kHz; saturation/clipping; gust trains | ✗ |
| Device coupling modes + mid-call transitions | handset / speakerphone (−15–25 dB + room) / earbud-BT (A2DP→HFP collapse) / car; distance moves −8 to −14 dB correlated with dialog acts (reading a card) | ✗ |
| Handling noise, fabric rub, occlusion | 20–80 ms contact transients; 1–5 s occlusion windows −6 to −20 dB + LP | ✗ |
| Coherent room reverb (speech AND noise, same room) | RT60: office 0.4–0.7 s, bathroom 1–2 s, stairwell 2+ s | ◐ (synthesized matched IRs; measured IRs out of scope) |
| Time-varying scenes | indoor→street +25–40 dB with reverb→open-air swap; ±10–20 dB within-call drift | ✗ |
| Whisper / low-effort confidential speech | no voicing; >25% absolute WER gap | ✗ |
| Compensatory behaviors (mic closer, cupping, moving away, repeat requests) | +10–20 dB instant capture gain when mitigating | ✗ (needs closed loop) |
| Speakerphone echo of agent into uplink | SER U(−10,+10) dB during double-talk; AEC re-convergence after phone moves | ◐ (EchoStage, stress-only) |

### 5.3 Speech production (the caller's mouth)

| Phenomenon | Parameters | Status |
|---|---|---|
| Filled pauses at corpus rates | 1.3–4.4/100 words human-human; collapses to ~0.8/100 talking to machines (ATIS vs Switchboard) | ◐ (disfluency.py, legacy TTS path only; native caller gets none) |
| Self-repairs with reparandum–edit–repair structure | 6–10 disfluent words/100; mid-phoneme truncation ("Bos- uh, Austin") | ✗ (text-level repeats only) |
| Trimodal silent-pause distribution | modes ~100 ms / ~450 ms / ~1.5 s; long class only in spontaneous speech | ✗ |
| Cognitive-load spike on alphanumerics | rate −30–40%, fillers ×2–3, mid-string 0.5–2 s pauses, restarts | ◐ (digit grouping + NATO hints; no load rendering) |
| Breath groups + audible pre-turn inhales | ~3.5 s groups; inhales 200–500 ms at −25 to −35 dB; canonical VAD false trigger | ✗ |
| Lip smacks, coughs, laughter | laughs ~5–6/10 min; speech-laughs distinct | ✗ |
| F0 declination + pitch reset; phrase-final lengthening; final lowering | 73% of inter-silence units negative slope | ✗ (per-turn TTS resets prosody every turn) |
| Amplitude trail-off losing last words | final 300–600 ms decaying to −10/−15 dB, SNR → 0–5 dB | ✗ |
| Uptalk; contrastive stress ("no, SIX-teen") with post-focus compression | L+H* +30–50% duration, +4–6 dB on corrected element | ✗ |
| Speech-rate variation | ~4 syl/s baseline (3.3–5.9); impatient 5.5–6; dictation 2.5–3; slows ~49 ms/syllable after machine errors | ◐ (persona gaps only, not rate) |
| Number chunking & spelling conventions | 3-3-4 chunking, 300–800 ms inter-group, list intonation, "double five", "B as in boy" | ◐ |
| Vocal fry / creak | ~2/3 of young US women, utterance-final; F0 <70 Hz breaks trackers | ✗ |
| Atypical populations | children (WER to 54–78% spontaneous), elderly (+10% abs), dysarthria (26–30%), stuttering (biased in all six commercial ASRs) | ✗ |
| Non-native phonology + code-switching | 5.8% of bilingual utterances contain a switch; L1-pronounced entities | ◐ (accent voices exist; no code-switching) |
| Entrainment/accommodation | convergence in rate/F0/intensity over the call — requires a closed loop | ✗ |

### 5.4 Conversation dynamics & timing

| Phenomenon | Parameters | Status |
|---|---|---|
| FTO distribution | mode ~200 ms, median 110–130 ms, right-skewed; conditioned on dialog act | ✗ (log-normal persona bands 150–900 ms; floor is pipeline latency) |
| Terminal overlap / negative gaps | ~20–40% of transitions begin in overlap; modal overlap <100 ms; <5% simultaneous speech | ✗ (structurally forbidden by serialized floor) |
| Simultaneous starts + resolution | one party drops out in 1–2 syllables with cut-off, winner recycles | ✗ |
| Backchannels in overlap | 6–12/min; placed ~700 ms after low-pitch regions ≥110 ms (Ward & Tsukahara) | ◐ (BackchannelPolicy, serialized, legacy path) |
| Gap-as-signal: dispreferred delay | >700 ms + "well…"/inbreath predicts rejection | ✗ |
| Other-initiated repair | once per ~84 s across 12 languages; escalation: open class → partial repeat → candidate understanding | ◐ (brain "struggle mode" prompt; not driven by actual mishearing) |
| Entity grounding: try-marking, installment delivery, read-back with one wrong digit | per-installment confirmation; rising-intonation try-marks | ◐ |
| Openings/closings (Schegloff); pre-closing reopens | "okay…alright" pre-closing; "oh wait, one more thing—" after terminal exchange | ✗ |
| Hold sequences + dead-air norms | 5 s unexplained silence hurts; "hello? you there?" at 4–6 s; repeat request at ~10 s | ✗ |
| Jefferson ~1 s standard-maximum silence → caller pursuit | reformulation race against the agent's late answer | ✗ |
| Mid-call suspension for third party + marked resumption | "hold on— [muffled −15 dB, LP 2 kHz] —sorry, go ahead" | ✗ |
| Collaborative completions | caller completes agent's projectable turn 200–500 ms early, sometimes wrong | ✗ |
| Barge-in on long monologues | ~1 in 5 voice-agent calls; >200 ms stop latency feels like "not listening" (Gemini-class models measured at 1.7–2.3 s) | ◐ (causal barge-in exists; preset-only) |
| Repeated-summons escalation | "hello?" at +4 s, louder at +9 s, hang-up ~+20 s | ✗ |

### 5.5 Edge-case catalog (essentially all ✗)

Angry/shouting escalation (43% of problem-callers raise their voice — National Customer Rage Survey 2023) · crying/distressed (WER +25–35% rel.) · intoxicated · elderly repetition loops (63% of 70+ have hearing loss) · child answering (worst ASR cohort) · hearing-impaired (+6–10 dB, constant repeats) · TTY/relay (20–60 s turn gaps, "go ahead" protocol) · heavy accent + limited proficiency (3–5× WER) · mid-call person swap ("talk to my husband") · multitasking/driving (lognormal response latency, median ~2.5 s, tail 10 s) · reading numbers from paper (chunks, 0.8–3 s think-pauses, mid-string corrections p≈0.3, restarts p≈0.15) · speakerphone group + proxy answerers + side conversations · goal change + retraction of a *confirmed* choice (AgentChangeBench: recovery 92%→49% across frontier models) · non-answers / contradictions / anticipatory over-answering · "are you a robot?" (44% of production callers demand a human up front; 55% react negatively to AI disclosure; 22% hang up) · adversarial probing (10–50% of agent interactions contain abusive elements) · announced 20–90 s hold-on-searching silences with foley · premature hangup + callback continuity (repeat contacts are 25–30% of inbound volume).

### 5.6 Missed even by the fan-out (completeness critic)

- **Post-misrecognition hyperarticulation** ("I. SAID. BOS-TON.") — the single most common human reaction to an agent error; paradoxically worsens ASR. Related: permanent switch to IVR-keyword register ("AGENT. REPRESENTATIVE. BILLING.") once bot is suspected.
- Talking-while-muted → silence → "sorry, I was on mute" + compressed restatement.
- **Undetected misunderstanding that persists** — caller mishears a price/slot, does not repair, proceeds on the wrong belief; surfaces turns later as apparent contradiction ("you said $40!").
- Prosodic sarcasm/indirect speech acts ("oh, GREAT") — transcript-identical to sincere forms; invisible to text judges.
- Confident misremembering — fluent wrong DOB/card with zero disfluency cues, corrected minutes later.
- Outbound answer-context family: voicemail + beep, Google/Apple call-screening bot (bot-answers-bot), busy/SIT tones, first-syllable cut-through clipping ("…llo? Hello?").
- Bluetooth profile mechanics mid-call (A2DP→HFP collapse the instant the mic opens; earbud dies; route toggles changing capture *and* playback).
- Whispered third-party coaching (spouse feeding answers off-mic, partially audible).
- Caller mirrors the agent's own TTS mispronunciation back, or disputes it ("it's pronounced Nguyen") — unique to synthetic-agent calls.
- Sustained physiological voice states: head-cold hyponasality, laryngitis, breathlessness, eating while talking, vocal fatigue over 20 min.
- Electrolarynx / AAC-device / voice-amplifier callers — a caller the agent must NOT treat as a bot.
- Announced time-budget pressure ("I've got two minutes") restructuring the whole dialogue.
- Cross-dialect semantics of slot values: "half seven", "quarter of five", MM/DD vs DD/MM, "double-oh-seven", email dictation grammar.
- Cross-call longitudinal memory claims, including FALSE memories ("the last agent said it was waived").
- Attention-lapse repair vs channel repair — same "sorry, what?", different correct agent response (verbatim repeat vs rephrase).
- Closing-phase choral "thank-you/bye" overlap; post-terminal reopens.
- Regulatory audio: recording beeps, mid-call interstitials, contact-center hubbub behind the agent (the bench's agent leg is studio-silent; no real contact-center recording is).
- Guided co-action pacing ("tap Settings…" → clicks, keyboard, sotto-voce self-narration).

---

## 6. The Gemini Live native caller: what it fixes, what it cannot

It already exists on `origin/main` (§4). What it buys: real prosody, continuous vocal identity across turns, latency-reactive behavior, genuine barge-in yielding, disfluencies for free.

What it does **not** fix (upstream's own list + this analysis):

1. **Spontaneous interaction is still off by default** — barge-ins/backchannels only via explicit presets; the harness state machine serializes the floor. Needs an explicit two-suite split: deterministic *scored* suite (current design) vs *realism* suite (naturalistic mode, spontaneous events on, scored only on realism KPIs + human ABX).
2. **Its ear is synthetic** — `configure_caller_perception` masks with seeded Gaussian noise at an SNR, not the actual degraded downlink through the actual channel. Perception loop still half-open.
3. **Same-family circularity** — caller, brain, agent, and judges are all Gemini. Run a slice with a non-Gemini caller mouth as a bias control; if scores shift materially by caller family, the benchmark measures entrainment, not capability.
4. Upstream's own nine: future-fact disclosure, causal leakage, determinism, reproducibility, coherent recording perspective, ambience/channel/echo, behavioral drift, correlation bias, cost. Plus: no text-level disfluency/backchannel machinery on the native path; no cross-simulator-release score merging without a bridge study.

---

## 7. Attack plan

### Step 0 — Make realism falsifiable (before adding a single perturbation)

1. **Commit to ONE acoustic reference perspective.** Recommend: *trunk-tap recording of a phone call*. Render BOTH legs through one coherent full-duplex channel model (matched codec, loss, echo, levels per direction). Collect 50–100 real calls recorded at that exact tap point as the reference corpus. Every downstream question — ABX validity, leg balance, whose-ear truth, what judges should hear — is undecidable until this exists.
2. **Statistical gate:** dGSLM-style event-rate + duration-distribution matching (IPU / pause / gap / overlap / backchannel per minute, JSD on histograms, same 180 ms-silence VAD segmentation) vs the reference corpus, as hard numeric CI thresholds in `realism_kpis.py`. Targets:

| Statistic | Target (source) |
|---|---|
| FTO mode / median | ~200 ms / 110–130 ms (Levinson & Torreira; Heldner & Edlund) |
| Transitions beginning in overlap | 20–27% (Switchboard CTS) |
| Simultaneous speech | <5% of speech stream (dyadic telephone) |
| Speech density | ~89% (CTS) |
| Backchannels | 6–12/min |
| Other-initiated repair | ~0.7/min |
| Disfluent words | 5–6/100 (human-human) |
| Filler density | 2–6% |
| Overlap % of duration | 13.9% (DIHARD CTS row; scene-dependent menu per deployment) |

3. **Perceptual gate:** blinded human ABX on **whole calls** (not snippets — the tells are long-range: timing structure, loop repetition, absent reactions), loudness- and codec-normalized against the matched real-tap corpus, every release, with a trained "spot the bot" panel that must log *which cue* gave it away. The per-cue error taxonomy becomes the backlog prioritization function. Replaces the circular LLM-ABX. "Not even 1% close" becomes a measured, monotonically shrinking discrimination rate.

### Step 1 — Close the perception loop (highest-leverage architectural change)

Feed the native caller the actual channel-degraded downlink audio; give the TTS-path caller a channel-aware STT+confidence proxy run on the degraded signal. Drive from what the caller *actually heard*: Lombard gain, repeat requests, "you're breaking up," hyperarticulation-after-error, mishearing-based wrong answers, mitigation actions (mic closer / speakerphone off). Unlocks the entire repair/adaptation phenomenology at once.

### Step 2 — Decouple conversational time from pipeline time

τ-Voice-style tick orchestration (the 20 ms grid is already the right substrate; decision cadence 1–2 s), or offline re-timing that masks brain+TTS latency behind sampled FTOs. Draw gaps from the Switchboard fit conditioned on dialog act (confirmations 100–300 ms; dispreferreds 700–1200 ms + "well…" preface); negative draws start caller TTS while the agent's final 100–400 ms still plays; backchannels at prosodic completion points; caller pursuit at ~1.2 s of agent silence.

### Step 3 — Dual-leg parameterized channel, published recipes wholesale

- **DNS Challenge:** SNR ~ U(0,40) dB, level U(−35,−15) dBFS, RIRs RT60 0.3–1.3 s (118k-RIR set).
- **AEC Challenge:** double-talk at SER U(−10,+10) dB, nonlinear loudspeaker distortion in 80% of cases; AEC half-duplex gate (softer direction −15–40 dB, 20–50 ms attack).
- **PLC Challenge:** replay real Teams burst-loss traces (bursts to 1 s, brackets to >40%); conceal via offline WebRTC NetEQ so losses sound like warble, not silence.
- **Codec tiers:** {clean, G.711, AMR-NB 12.2, AMR-NB 5.9, Opus 8k}; 1–3 renegotiation events/call with 50–150 ms glitches.
- **Delay tiers:** {80, 200, 350, 500} ms one-way, asymmetric.
- Applied to **both directions** — the agent must be heard through the same lossy line.

### Step 4 — Edge cases as a persona × event DSL, not one-off scripts

~12 persona archetypes (emotional state machine; population voice: elderly/child/accented/hearing-impaired/…; patience & overlap propensity; channel-management style; timing profile so no two calls share a fingerprint) × ~20 scripted mid-call event types (goal shift after confirmation, retraction, person swap, hold-and-search with foley, drop+callback pair, mute episode, third-party suspension, are-you-a-robot, network transition mid-sentence, time-budget announcement). Factorial-with-sampling coverage. Phenomenon-specific probes: hallucination rate on burst-obliterated content (agent confidently filling in destroyed digits = severe failure), duplicate-request dedup after "hello? you there?", retraction handling, hyperarticulation recovery, repeat-verbatim vs rephrase choice.

### Step 5 — Ground-truth against reality

Low-volume real-line tier: bridge the simulated caller through Twilio/SIP to the agent's phone endpoint, record both legs, run the same judges, and diff audio statistics between simulated and real-line calls of the same scenarios. (Hamming/Coval demonstrate the pattern commercially.)

### Playback honesty fixes (cheap, immediate, independent of everything above)

1. Label the master's perspective truthfully (or render a true single-perspective master per §7.0's tap choice).
2. Split `interrupted` provenance: `caller_bargein` vs `model_yield` vs `bench_cut` — three distinct markers; remove the dedupe suppression.
3. Render underrun/starvation events in the UI; fix painted-extent math.
4. Badge reconnect windows where receipt is unproven ("recorded, delivery unconfirmed").
5. Replace the four legacy demo bundles with v3 captures — today, every bundle a stakeholder can play is a reconstruction, which is exactly why the product *feels* cut-paste.
6. Log real websocket arrival timestamps (both directions) into the audit stream so recorded-grid vs actual-transport divergence is measurable.

---

## 8. Sequencing note

`origin/main`'s Stage 1 (native caller, dual-leg scenes, recorder v3, evidence gating, KPI/ABX scaffolding) is the foundation for Steps 1–4. **Syncing local `main` to `origin/main` (clean fast-forward; no local-only commits) is the prerequisite for this entire plan.**

---

*Provenance: 10-agent research workflow (7 web-research domains with cited literature — ITU-T G.114/G.131/G.711, Levinson & Torreira 2015, Heldner & Edlund 2010, Shriberg, Dingemanse et al. 2015, Smeds 2015, Brungart 2001, DNS/AEC/PLC Challenges, WHAM/VOiCES, Full-Duplex-Bench, τ-Voice, dGSLM, SpokenWOZ, AgentChangeBench — plus 2 adversarial repo audits and a completeness critic), 2026-08-24. Paper: arXiv 2605.13841v2.*
