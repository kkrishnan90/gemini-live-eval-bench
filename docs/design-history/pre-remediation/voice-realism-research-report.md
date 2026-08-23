# Voice-to-voice evaluation realism: research and architecture report

**Project:** Gemini Live Eval Bench  
**Research date:** 23 August 2026  
**Scope:** The current repository, EVA-Bench v2, and primary research on human telephone conversation, speech production, acoustic environments, and conversational-quality testing.

## Executive conclusion

Users are hearing a synthetic assembly because the artifact is, in several important senses, assembled. The model under test produces native audio in real time, but the simulated caller is generated as a sequence of independent text-model and TTS jobs, its interaction behavior is added by turn-level random rules, and the final `conversation.wav` is produced after the call by adding two differently rendered audio legs. The result can be semantically correct and evaluation-valid while still lacking the continuous physiology, shared acoustic scene, causal timing, prosodic adaptation, and interactional coordination of a real call.

This is not mainly a waveform-quality problem. The largest defects are above the waveform:

1. **Causal interaction is violated.** Once the model finishes generating, the simulator sees the complete output transcript and starts composing and synthesizing its reply while some of that output is still only queued for playback. If a barge-in then occurs, the caller can react to words it had not yet heard.
2. **The caller has no continuous vocal identity.** Every turn is a separate Gemini TTS request, and the code deliberately changes the style prompt and pace hint per turn. The same nominal caller can therefore reset in pitch, energy, speaking rate, stance, articulation, and room presence at every boundary.
3. **Interactional events are decorative rather than caused.** Fillers are injected into completed text; backchannels are selected by a fixed coin flip; barge-ins occur at random fractions of the model turn. Real fillers, continuers, repairs, and interruptions are tied to planning difficulty, semantic completion, stance, and prosodic cues.
4. **The master has no coherent listening point.** It adds the post-uplink caller channel to an independently processed “caller-heard” model channel. That is neither a network call recording nor a microphone recording in one room. The two legs do not share one continuous acoustic scene.
5. **Scenario design optimizes evaluator determinism at the expense of human behavior.** The simulated user receives the complete goal, entities, and exact decision tree at once and is ordered to provide needed information promptly, avoid repetition, and treat verbal promises as fulfillment. This produces a cooperative, evaluation-aware caller who discloses information like a checklist.
6. **Several realism controls are not actually varied in production.** The full persona generally does not reach the worker, the trial seed defaults to zero and is not derived from `trial_index`, all built-in perturbations use seed 42, and dynamic noise events and volume fluctuation exist in code but are off in the registered presets.

The fixed Gemini Live API model must remain completely unchanged. The correct intervention boundary is the **evaluation harness**: simulated-user cognition and audio, causal scheduling, scenario schema, acoustic capture, validation, metrics, and study design. Raw model I/O must remain the source of benchmark truth; a perceptual review master should be a separately versioned derivative.

## 1. What this project currently does

The repository is an EVA-Bench-inspired end-to-end evaluator for a fixed Gemini Live voice agent. Its core flow is:

```text
scenario + persona_id + initial DB + expected final DB
                     │
                     ▼
       text simulator brain (Gemini generate_content)
                     │ completed caller text
                     ▼
       Gemini TTS request, independently per caller turn
                     │ 16 kHz PCM, paced on a 20 ms mic grid
                     ▼
       caller perturbation chain ──► fixed Gemini Live API agent
                                           │
                                           ├─ tool calls ──► deterministic mock DB
                                           ├─ output transcript ──► simulator brain
                                           └─ 24 kHz native model audio
                                                        │
                                                        ▼
                         post-call leg alignment and mono/stereo master mix
```

This design has strong evaluation foundations:

- The agent under test receives actual audio, not text.
- Tool execution and database end state are deterministic and auditable.
- Raw user, raw model, caller-heard model, bus events, transcripts, tool logs, and a listening master are preserved.
- The project measures task completion, faithfulness, speech fidelity, progression, conciseness, and turn-taking, with simulator gating and repeated trials.
- The audio bus uses a continuous 20 ms uplink grid, which is the right primitive for real-time testing.

Those properties should be retained. The realism problem comes from how the caller and review artifact are produced around that solid core.

### Evidence in the current worktree

The most consequential observations are directly visible in the implementation:

- `TrialSpec.seed` defaults to `0`, while the orchestrator passes `trial_index` but does not set a seed: `services/trial-worker/src/trial_worker/worker.py:146-165` and `services/orchestrator/src/orchestrator/consumer.py:479-488`.
- Registered perturbations use `seed=42`, and their `NoiseSpec`s do not enable dynamic events: `services/orchestrator/src/orchestrator/resolvers.py:53-112`. Both `dynamic_events` and `volume_fluctuation` default to false: `libs/schemas/src/eval_schemas/perturbation.py`.
- The scenario schema stores only `persona_id`; it does not embed the richer `Persona`: `libs/schemas/src/eval_schemas/scenario.py:21-32,77-91`.
- In the absence of `TrialSpec.persona`, the worker constructs a `Persona` containing only the ID: `worker.py:400-407`. The brain does not interpret that ID, and renders it as “An ordinary caller with no special traits”: `simulator/brain.py:293-310`.
- Zomato trials forcibly select `hi-in-natural-f`, taking voice selection away from the scenario persona: `consumer.py:468-486`.
- The simulator brain consumes the Live model's output transcription rather than the audio the caller would hear: `brain.py:313-318` and `worker.py:937-949`.
- The caller reply is prefetched from the complete model transcript while the tail of the model audio is still playing: `worker.py:837-864`.
- Each caller turn gets a different style paraphrase and optional faster/slower hint: `worker.py:1011-1041` and `tts/registry.py:233-255`.
- Text fillers, repeated words, ellipses, and paragraph breaks are injected after the brain has decided the turn: `simulator/disfluency.py:1-21,130-195`. The altered spoken form is not entered into the brain's conversational history.
- A backchannel is independently synthesized and played when a probability rule fires, without testing for a prosodic or semantic opportunity: `worker.py:865-879,951-986`.
- `conversation.wav` is generated after the interaction by resampling and sample-wise summing the post-chain user leg and the independently rendered agent-heard leg: `libs/audiobus/src/audiobus/recorder.py:252-315`.
- Downlink room tone is created only when an agent PCM block passes through the renderer, while gaps are padded separately with digital silence: `libs/audiobus/src/audiobus/downlink.py:52-84` and `recorder.py:230-239`. The “room” therefore switches on with model speech.

These are not merely aesthetic concerns. Causal leakage, inactive personas, and repeated seeds can change agent behavior and therefore threaten score attribution.

## 2. What EVA-Bench actually established

[EVA-Bench v2](https://arxiv.org/html/2605.13841v2) makes two distinct contributions: a validated bot-to-bot simulation protocol and a layered measurement system. It is important to copy those ideas without treating every audio-rendering choice as a human-realism gold standard.

### 2.1 Protocol and data design

EVA-Bench uses 213 scenarios across airline customer service, healthcare HR service delivery, and enterprise IT service management. A scenario contains an explicit user goal and constraints, a persona, a decision tree, an initial tool database, and a ground-truth final state. The decision tree removes ambiguity from user choices, and key spoken entities deliberately stress audio understanding.

Its simulated caller is a cascade implemented through an ElevenLabs conversational agent: realtime STT, an LLM, and conversational TTS. The two systems exchange audio over a live WebSocket. In the published setup, the simulator uses telephony-grade μ-law audio, an eager turn detector, a conversational/expressive TTS mode, and four accent/gender voice variants. The agent under test is evaluated across cascade, hybrid, and speech-to-speech architectures.

The benchmark independently varies accents, background environments, connection degradation, and a small set of behavioral personas. It evaluates all clean scenarios with repeated trials and a subset under controlled perturbations. This isolation is scientifically valuable: accent must not silently change patience, noise must not silently change the task, and a persona must not change the acoustic channel unless that coupling is an explicit experimental condition.

### 2.2 Simulator validation is a prerequisite, not an afterthought

Every completed conversation is gated before agent scoring:

- a deterministic valid-ending check;
- an LLM judge for user behavioral fidelity against defined corruption types;
- an audio-language judge for whether the caller audio said the intended content.

The paper reports that 12% of trials required regeneration because of simulator error, almost all due to behavioral drift rather than speech fidelity. That is a key result for this project: sophisticated audio does not make the simulated user trustworthy. The simulator must be evaluated as an instrument.

### 2.3 Accuracy, experience, and repeatability are separate

EVA-A combines exact task completion, policy/tool faithfulness, and audio-level speech fidelity. Task completion is a binary comparison of canonicalized final database state. EVA-X combines progression, spoken conciseness, and timestamp-based turn-taking. Diagnostic metrics explain failures without changing the composite definition.

Repeated trials produce pass@1, pass@k, and pass^k, separating occasional capability from reliability. This project correctly follows that philosophy, but repetitions are informative only if they are independent samples. Reusing seed zero in the worker and seed 42 in perturbations makes k nominally larger without providing k independent caller/acoustic realizations.

### 2.4 What EVA-Bench does not solve

EVA-Bench's mixed recording is a human-review artifact; metric inputs come from more precise legs and logs. The paper itself notes limitations of bot-to-bot simulation and its caller cascade: the default user is direct and efficient, does not systematically interrupt, and may underrepresent natural disfluency. It explicitly identifies broader caller behavior, interruptions, and disfluencies as future work.

The framework also avoids speculative latency-reduction strategies in the reported experiments. The current repository's full-transcript reply prefetch is therefore a local design choice, not an EVA requirement.

The right reading is:

- **Adopt:** scenario determinism, controlled axes, simulator validation, audio-level fidelity, timestamp metrics, repeated-trial reliability, immutable raw artifacts.
- **Extend:** causal simulated listening, human behavioral coverage, shared acoustic scenes, simulator-naturalness validation, and real-call calibration.
- **Do not infer:** that a sum-mixed bot-to-bot recording will sound like two humans actually made a call.

The [open-source EVA implementation](https://github.com/ServiceNow/eva) is useful as a reproducibility reference, especially for its audio-interface and validation boundaries, but its simulator/provider choices should not be copied blindly into a Gemini-specific benchmark.

## 3. What real telephone conversation contains

Realism is not “add pauses, um, and cafe noise.” It emerges from interacting processes operating at different timescales.

### 3.1 Turn exchange is fast, predictive, and context-dependent

Across ten languages, Stivers and colleagues found a universal tendency to minimize both silence and overlap, with language-specific offsets generally within a few hundred milliseconds ([PNAS/PubMed study](https://pubmed.ncbi.nlm.nih.gov/19553212/)). A common conversational gap is roughly 200 ms—much shorter than the time needed to formulate a new sentence from scratch.

Humans achieve this by planning before the current speaker stops. Neural and behavioral evidence shows that listeners begin planning after the critical information needed for an answer becomes available, often hundreds of milliseconds or seconds before turn end ([Bögels et al., Scientific Reports](https://www.nature.com/articles/srep12881)). This has a precise engineering implication:

> A simulator may plan from an already heard semantic prefix, but it may not condition its substantive reply on future audio merely because the model's server-side transcript is complete.

Turn timing is not one normal distribution. Questions, confirmations, refusals, emotional disclosures, number dictation, repair initiations, and closings have different gap and overlap patterns. The same 250 ms pause can indicate ordinary floor transfer after a question, hesitation before a dispreferred answer, or impatience after a failed repair.

### 3.2 Prosody is jointly regulated

Conversation partners adapt to one another. Levitan and Hirschberg found entrainment across energy, pitch, speaking rate, and voice quality at both session and turn levels ([ISCA Interspeech paper](https://www.isca-archive.org/interspeech_2011/levitan11_interspeech.html)). Real callers do not sample a fresh “slightly faster” or “slightly slower” identity independently each turn. They retain a baseline voice while making local, motivated adjustments:

- slowing and increasing articulation for a confirmation code;
- lowering energy after resolution;
- raising intensity after two failed repairs;
- matching or resisting the other speaker's pace;
- lengthening the final syllable when holding the floor;
- compressing a predictable acknowledgment.

This continuity is one of the strongest cues that separate a conversation from stitched voice-over clips.

### 3.3 Disfluencies communicate planning state

Filled pauses are signals, not ornaments. Clark and Fox Tree showed that English “uh” and “um” conventionally project different expected delays ([Cognition/PubMed](https://pubmed.ncbi.nlm.nih.gov/12062148/)). Bortfeld and colleagues found that disfluency rates vary with planning difficulty, conversational role, topic, and interaction conditions ([Language and Speech paper](https://heatherbortfeld.com/wp-content/uploads/2016/09/bortfeld_etal_ls2001.pdf)).

A plausible simulated caller therefore hesitates when retrieving an identifier, revises a complex constraint, realizes a misunderstanding, or delivers a socially difficult response. Randomly prefixing a polished turn with “um…” creates a theatrical performance of hesitation while leaving the syntax, timing, and subsequent self-repair unchanged. Listeners hear that mismatch.

Other missing human sounds include inhalation before a long turn, mouth noise, sighs, laughter, coughs, sniffing, word fragments, lengthening, creaky turn endings, and abandoned utterances. These must remain sparse and context-licensed; uniformly adding them is another synthetic signature.

### 3.4 Backchannels and interruptions are placed, not sprinkled

Backchannels are driven by prosodic and semantic opportunities. Ward and Tsukahara showed that short acknowledgments are cued by features such as a low-pitch region late in the current speaker's utterance ([Journal of Pragmatics author page](https://www.cs.utep.edu/nigel/abstracts/jprag00.html)). Their form also conveys stance: “mm-hm,” “right,” “oh,” and a skeptical “okay…” are not interchangeable.

Interruptions likewise have functions:

- **cooperative completion** when the next content is obvious;
- **recognition/grounding** (“yes, that's the one”);
- **repair** when a code or premise is wrong;
- **floor competition** under impatience or urgency;
- **channel check** after silence or packet loss;
- **accidental overlap** from end-of-turn prediction error.

A random 15–60% point in every model utterance cannot distinguish these. Worse, generating the full caller response before deciding to interrupt allows the reply to use unheard content.

### 3.5 Noise changes the speaker, not only the waveform

The Lombard effect is more than additional volume. Speakers in noise change fundamental frequency, spectral tilt, vowel duration, articulation, modulation, and timing. The degree and strategy depend on the noise and whether another person must actually understand them. Interactive studies find richer adaptation than passive read-speech playback ([Summers et al., JASA/PubMed](https://pubmed.ncbi.nlm.nih.gov/3183209/); [Garnier et al., JASA/PubMed](https://pubmed.ncbi.nlm.nih.gov/20008681/)).

An additive cafe bed plus the instruction “speak louder and slower” approximates one part of this effect, but it does not create interactive vocal effort. It also cannot reproduce microphone occlusion, head motion, handset handling, automatic gain control, or a passing event that makes the caller pause and repeat.

Real noisy-speech corpora distinguish recordings made in actual environments from simulated clean speech mixed with noise. The [CHiME-4 data description](https://www.chimechallenge.org/challenges/chime4/data) explicitly preserves both real and simulated conditions because additive mixing is not equivalent to recording speech and noise together.

### 3.6 A phone call has a capture perspective

There is no generic “real recording.” At least three valid artifacts exist:

1. **Network dual-leg recorder:** both encoded directions aligned at a server or contact-center recorder. No caller room acoustics should be applied to the downlink as if re-recorded by a microphone.
2. **Caller-room microphone:** caller is near-field; remote agent emerges from speaker/earpiece, is quieter and filtered, and leaks into the same microphone through one room impulse response and real echo cancellation.
3. **Reviewer stereo diagnostic:** isolated directions placed left/right for analysis. Useful, but not intended to masquerade as a natural capture.

The current master combines the caller's uplink with a hypothetical earpiece-rendered model signal. It claims a single point without modeling a single physical point. Different noise/room processes appear and disappear across legs, so listeners perceive seams.

Acoustic echo is also a duplex system problem: playback-to-microphone coupling, nonlinear handset behavior, double-talk, and echo-canceller adaptation interact over time. [ITU-T G.168](https://www.itu.int/rec/T-REC-G.168/) exists because a fixed delayed copy at one gain is not enough to characterize conversational echo.

## 4. Gap analysis: why this recording sounds synthesized

| Priority | Current behavior | Perceptual symptom | Evaluation risk |
|---|---|---|---|
| Critical | Brain/TTS prefetch uses the completed output transcript before queued audio is heard | Caller answers too quickly or knows the end of an interrupted sentence | Agent response to barge-in is tested against an impossible caller |
| Critical | Full persona is usually absent; `persona_id` alone renders neutral | “Impatient,” “confused,” or local personas sound behaviorally alike | Labeled persona cells are not the intervention they claim to be |
| Critical | Trial seed is always zero; perturbation seeds are 42 | Repeated gap, filler, backchannel, barge-in, noise, and voice patterns | k trials are not independent samples; uncertainty is understated |
| High | Independent TTS request and style/pace rotation per turn | Same speaker subtly changes identity at clip boundaries | Human naturalness falls; variance is harness-driven |
| High | Simulator consumes a perfect/degraded text transcript, not heard audio | No response to tone, emotion, hesitation, audibility, or partial speech | Audio-native behaviors of the fixed model are not fully exercised |
| High | Text-level random “humanization” after the brain decision | Performed fillers, repeated-word artifacts, implausible pauses | Spoken content and simulator history diverge |
| High | Random backchannels and fraction-based barge-ins | Acknowledgments land during names, numbers, or syntactically wrong places | Turn-taking scores measure the scheduler more than agent behavior |
| High | Post-call sum of incompatible acoustic legs | Gated room tone, level/presence jumps, “pasted together” master | Reviewer judgment conflates mix defects with model defects |
| High | Caller always opens immediately by default | Collision if the evaluated agent produces an unsolicited greeting | Opening-turn behavior is biased by harness convention |
| Medium | Static background bed; dynamic events and gain wander off in presets | Looping/stationary ambience; no event-driven pause or repair | Robustness coverage is narrower than labels imply |
| Medium | Prompt says provide needed data and never make the agent ask twice | Checklist disclosure and unnaturally cooperative repair | Agent is not tested on realistic elicitation and grounding |
| Medium | Full multi-intent goal is visible to brain from turn one | Caller packages multiple issues too neatly | Overestimates agent performance on progressive disclosure |
| Medium | Rule treats verbal promise as task fulfillment | Premature satisfaction and clean closing | Misses confirmation, trust, and failed-action handling |
| Medium | Simplistic echo timeline and no shared continuous scene | Echo/noise appears discontinuously or implausibly | Duplex robustness is not faithfully characterized |

### The four dominant “stitched” cues

If only four causes can be addressed first, choose these:

1. **Turn-to-turn voice reset:** independent TTS plus per-turn style rotation.
2. **Boundary timing:** reply onset is controlled by asynchronous job readiness and future-transcript prefetch rather than by a heard semantic commit point.
3. **Scene discontinuity:** downlink room tone is rendered only during model PCM while recorder gaps are zeros; each leg has a different acoustic ontology.
4. **Behavioral independence:** a finished text response is decorated with random speech events rather than produced through incremental uncertainty and grounding.

Codec filtering or a better noise file will not compensate for those defects.

## 5. The asynchronous Gemini TTS problem

Google's own distinction is instructive: [Gemini TTS is designed for controlled text recitation](https://ai.google.dev/gemini-api/docs/speech-generation), whereas the [Live API processes continuous realtime input incrementally](https://ai.google.dev/api/live). TTS can produce expressive, natural audio, but one stateless request per turn is not itself a conversational speech system.

The current implementation starts streaming TTS under the tail of model playback and waits for a safety prefill before opening the mic. This improves average gap duration, but it couples audible timing to cloud generation speed. Three separate clocks are collapsed:

- **cognitive availability:** when the caller has heard enough to decide what to say;
- **motor launch:** when a person would start speaking;
- **asset readiness:** when enough synthesized PCM happens to be buffered.

That produces two bad regimes. Fast TTS plus future-transcript prefetch can create clairvoyantly quick responses; slow TTS creates a dead pause unrelated to the difficulty or social meaning of the turn.

### Safe ways to use asynchronous TTS

If Gemini TTS must remain the caller voice in the first redesign:

- Freeze one voice identity and one baseline audio profile for the entire trial. Do **not** rotate style or pace by turn.
- Maintain a caller state with slowly evolving affect, effort, and vocal baseline. Pass the same scene/character prompt every turn; add only context-licensed local direction.
- Decide a semantic action from the **heard prefix**. Start TTS only after that action is causally available. A response can be synthesized while the last nonessential tail plays, but its content must not depend on that tail.
- Launch speech only after both conditions are true: PCM is ready and a conversationally plausible opportunity has arrived. Asset readiness must never be the sole turn detector.
- For a substantive barge-in, decide the interruption first, capture the exact heard transcript/audio boundary, then generate the interrupting utterance from that prefix. Cancel any reply prepared from later content.
- Pre-generate only semantically invariant items: short channel checks, generic continuers, breaths, and perhaps scenario-specific opening variants. Do not pre-generate adaptive answers.
- Preserve the exact spoken realization in simulator state. If TTS text contains a correction or filler that changes discourse interpretation, future turns and gates must know what was actually spoken.
- Cache pronunciations or audio fragments only for diagnostics. Splicing entity audio into otherwise generated speech will usually worsen coarticulation and seams.

For a higher-fidelity tier, replace the text-brain/stateless-TTS caller with a separately frozen realtime audio-native simulator that listens to `agent_heard` audio and emits streaming audio. This changes the simulator, not the Live model under test. It must be versioned, validated, and preferably diversified across simulator families so benchmarking is not overfit to one interlocutor. A human-recorded branch library is another valuable calibration tier for fixed canonical cases, though it cannot cover arbitrary adaptive dialogue alone.

## 6. Recommended target architecture

### 6.1 Immutable benchmark boundary

Create a machine-enforced `AgentUnderTestConfig` lock:

- fixed Live API model identifier and version;
- fixed session/generation configuration;
- fixed system instruction and tool surface for a benchmark release;
- hash recorded in every manifest;
- a test that fails if a realism change modifies any of these fields.

All recommendations below occur outside this boundary.

### 6.2 Separate truth from presentation

Produce and label two artifact families:

**Evaluation truth**

- exact 16 kHz PCM delivered to the Live API;
- exact raw 24 kHz PCM received from the Live API;
- time-aligned partial/final transcripts;
- activity, interruption, tool, buffer, and cancellation events;
- caller intent and actually spoken realization;
- harness/model/config/seed hashes.

These inputs are immutable and drive metrics.

**Perceptual review artifacts**

- `network_recording.wav`: aligned dual-direction telephony capture;
- `caller_room.wav`: one physically modeled microphone perspective, if desired;
- `diagnostic_stereo.wav`: isolated directions for debugging.

No presentation renderer may alter evaluation truth or be passed back into the agent. Review UIs must state the perspective. This prevents a bad master from being mistaken for bad Live output.

### 6.3 Causal conversation controller

Replace the turn-level loop with an event-sourced controller:

```text
model PCM/transcript deltas
        │
        ▼
heard-prefix ledger ──► incremental semantic hypotheses
        │                            │
        │                    response-planning state
        │                            │
prosodic/semantic turn cues ──► hold / backchannel / repair / barge / take turn
                                     │
                              causally valid utterance plan
                                     │
                               async speech rendering
                                     │
                        onset gate: opportunity AND PCM ready
```

Every simulator decision should store:

- the latest model audio timestamp actually heard;
- transcript revision/version and confidence;
- dialogue act and critical-information commit point;
- why the caller acted (`answer_ready`, `repair_wrong_id`, `floor_available`, etc.);
- planned versus actual onset;
- any unheard model tail invalidated by an interruption.

This makes realism auditable rather than impressionistic.

### 6.4 Scenario schema v2: semantic contract plus human realization

Keep the deterministic goal, decision tree, entities, DB, and ground truth. Add a separate realization layer:

- explicit full `Persona`, not only an ID;
- who is expected to greet first and a timeout/fallback policy;
- 3–5 permitted opening variants;
- information ownership and disclosure schedule: volunteered, disclosed after category question, disclosed only after specific request;
- knowledge confidence and memory state for each entity;
- correction and repair strategy;
- task familiarity and technical literacy;
- affect baseline and transition triggers;
- urgency/stakes and patience budget;
- preferred language, code-switching norms, locale, and pronunciation behavior;
- verbosity by dialogue act rather than one global adjective;
- backchannel repertoire and opportunity sensitivity;
- interruption triggers and functions, not only probabilities;
- physical environment and what events the caller can perceive;
- relationship/history with the organization;
- call-ending expectations and confirmation needs.

Do not feed the entire multi-intent brief as a polished paragraph the caller can simply recite. Give the brain an internal fact graph and a disclosure policy. The deterministic judge can still know the full goal, while the caller reveals it incrementally.

### 6.5 Interaction behavior model

Use conditional policies learned or calibrated from real calls:

- response timing conditioned on dialogue act, information availability, preference, persona state, and preceding turn length;
- backchannel opportunities detected from model-audio prosody plus incomplete/complete semantic units;
- interruption triggers tied to errors, recognition, urgency, repetition, and floor competition;
- repair sequences that distinguish “didn't hear,” “heard the wrong value,” and “understood but disagreed”;
- disfluency generated during planning, with word fragments, pauses, and repair target connected;
- affect and entrainment as slowly changing state, not independent per-turn style hints.

Randomness still matters, but it should choose among contextually valid alternatives. A seeded random draw should never manufacture an impossible event.

### 6.6 Acoustic scene and duplex channel

Build one continuous scene timeline per trial:

- continuous background and device noise, including silence periods;
- nonstationary events with annotated onset, spatial position, and caller perception;
- shared room impulse response for a caller-room artifact;
- microphone/handset transfer function, handling noise, and slow head/device movement;
- plausible AGC/compression and clipping behavior;
- time-varying network delay, jitter, packet loss, codec, and loss concealment by direction;
- properly aligned echo path and echo-canceller state across the full call, including double-talk;
- caller vocal-effort behavior coupled to audible noise events.

Use real co-recorded or replay-and-re-recorded conditions for calibration, not only additive beds. Keep clean, isolated signals so every transformation is reproducible.

## 7. Validation and measurement plan

### 7.1 Add simulator-instrument metrics

Before scoring the Live model, gate the trial on:

1. **Behavioral fidelity:** existing goal/decision-tree compliance.
2. **Speech fidelity:** caller audio conveyed intended entities and meaning.
3. **Causal fidelity:** every response used only the prefix actually heard at its decision timestamp.
4. **Acoustic continuity:** no unexplained room-tone, loudness, spectral, or phase discontinuity at turn boundaries.
5. **Persona realization:** blinded judge can distinguish assigned persona above chance without seeing the label, while task semantics remain constant.
6. **Interaction plausibility:** backchannels, interruptions, repairs, and gaps are context-licensed.
7. **Seed independence:** repetitions vary on intended stochastic axes and remain invariant on the scenario contract.

Failed simulator trials should be regenerated and counted, exactly as EVA-Bench counts simulator failures. A lower model score is never the remedy for a corrupt caller.

### 7.2 Calibrate distributions, not magic thresholds

Build a consented reference set of real human-to-human task-oriented calls matching target languages, devices, and domains. Public telephone corpora can initialize turn-timing work, but customer-support, Indian multilingual, and noisy mobile contexts require domain-matched recordings.

From the reference set, measure by dialogue act and condition:

- gap and overlap distributions;
- response onset relative to critical information and turn end;
- speaking-rate and F0 continuity within a caller;
- breath-group and pause distributions;
- disfluency, repair, and abandonment rates;
- backchannel opportunity and realization rates;
- interruption function and success/yield behavior;
- loudness, spectral, and noise-floor continuity;
- code-switching and entity-pronunciation patterns.

Targets should be confidence bands around those stratified distributions, not a universal “200 ms gap” rule.

### 7.3 Human perceptual studies

Follow conversational-quality principles, not only clip MOS. [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800/) distinguishes listening tests from conversation-opinion testing; realism of an interaction requires subjects to experience or judge the dialogue, not only isolated voice quality.

Use three complementary protocols:

- **ABX realism:** current versus candidate master, randomized and level-matched; “which sounds more like a call that actually happened?”
- **Boundary seam test:** play windows centered on speaker changes and ask for discontinuity detection.
- **Conversation test:** a human interacts with the same fixed Live agent under a matched scenario; compare outcomes and interaction distributions to the simulator.

Collect separate ratings for voice identity continuity, causal appropriateness, turn timing, prosodic responsiveness, acoustic-scene continuity, and overall authenticity. A single naturalness score cannot diagnose regressions.

### 7.4 Protect longitudinal validity

Changing the simulator changes the measurement instrument. Therefore:

- version and freeze simulator, acoustic renderer, scenario realization schema, judges, and thresholds per benchmark release;
- retain raw artifacts so metrics can be recomputed;
- run an old/new bridge set over the same fixed agent configuration;
- publish deltas and confidence intervals; do not directly compare old and new headline scores without rebaselining;
- use paired seeds for agent comparisons within a release and distinct derived seeds across trials;
- include simulator identity as a variance component.

## 8. Prioritized implementation roadmap

### P0 — restore causal and experimental validity

1. Derive `trial_seed = H(run_id, scenario_id, condition_id, trial_index)` and pass it into every stochastic component. Preserve paired seeds across agent configurations; never reuse one seed for all k trials.
2. Resolve full persona objects before constructing `TrialSpec`; fail closed if a nonstandard persona ID cannot be resolved. Remove the unconditional Zomato voice override or make it an explicit acoustic condition.
3. Remove per-turn style/pace rotation. Freeze one baseline voice profile per trial.
4. Eliminate full-transcript prefetch. Build replies from an actually heard, timestamped prefix; on barge-in, discard any plan that contains unheard content.
5. Define explicit opening ownership and collision behavior.
6. Label the current `conversation.wav` as a diagnostic mix, not a real-call capture. Add a clean network dual-leg recording first.
7. Add manifest assertions showing which advertised features were active. Do not report dynamic ambience or volume fluctuation when preset flags are false.

### P1 — improve the caller while retaining Gemini TTS

1. Introduce scenario v2 realization fields and progressive disclosure.
2. Add incremental semantic planning and contextual response-onset control.
3. Replace random backchannels/barge-in fractions with opportunity- and function-based policies.
4. Make disfluency and repair part of the utterance plan and brain history.
5. Maintain slow caller state for affect, effort, rate, and entrainment; direct TTS locally without changing identity.
6. Build a continuous acoustic scene and repair the full-call echo/duplex timeline.
7. Add causal, persona, interaction, and acoustic-continuity gates.

### P2 — establish high-realism and calibration tiers

1. Add a frozen realtime audio-listening simulator condition.
2. Add a professionally/human-recorded adaptive branch set for canonical scenarios.
3. Gather consented domain-matched real calls and fit conditional behavior distributions.
4. Run multilingual/code-switching and device/environment-specific calibration.
5. Conduct recurring ABX, seam, and conversation-opinion studies before releasing a harness version.

## 9. Highest-value experiments

Run these as paired comparisons using the same fixed Live model, scenario, and agent configuration:

| Experiment | Current | Candidate | What it isolates |
|---|---|---|---|
| Voice continuity | per-turn style/pace variation | one trial-level voice state | TTS identity reset |
| Causality | completed-transcript prefetch | heard-prefix planning | clairvoyant timing/content |
| Caller perception | text transcript to brain | actual downlink audio to simulator | prosody, audibility, emotion response |
| Backchannels | fixed-probability token | prosody/semantics-licensed continuer | placement plausibility |
| Barge-in | random utterance fraction | function-triggered interruption | causal and social validity |
| Ambience | additive static bed | continuous event scene / real co-recording | scene realism and Lombard coupling |
| Master | current leg sum | network recording and caller-room variants | capture-perspective mismatch |
| Scenario | complete brief | fact graph + disclosure policy | checklist behavior |

The first ABX should test only “per-turn voice rotation off” and “coherent network master.” Those are low-complexity changes likely to produce an immediately audible gain. The first validity study should test causal heard-prefix planning; it is the most important scientific correction even if its perceptual effect is subtler.

## 10. Definition of done

The project should not claim that a playback is “a real recording” merely because a listener score improves. A benchmark release is ready when:

- the Live model/config boundary is hashed and unchanged;
- every repeated trial has an independent, reproducible seed;
- full persona and active perturbation configuration are visible in the manifest;
- no caller decision uses unheard model content;
- caller intent, spoken realization, and heard-prefix provenance agree;
- review artifacts declare a coherent capture perspective;
- simulator failure rates are reported separately from agent failures;
- human ABX and conversation tests show improvement with confidence intervals;
- behavior/timing/acoustic distributions are compared with domain-matched real calls;
- old/new harness scores are bridged rather than silently pooled.

## Final assessment

The present bench is closer to a strong **functional voice-agent evaluator** than to a convincing **recording of a naturally occurring conversation**. Its most valuable assets—fixed Live agent, audio-in/audio-out execution, deterministic tools, raw artifacts, simulator gating, and layered metrics—should remain. The next step is not to make the evaluated model more human; that would invalidate the benchmark. It is to make the *caller instrument and observation system* causal, continuous, physically coherent, and empirically calibrated.

The guiding design rule is:

> Preserve deterministic task truth, but generate human surface behavior from what the caller has actually heard, in one continuous voice and one declared acoustic world.

