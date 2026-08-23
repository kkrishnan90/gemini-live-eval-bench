# Voice realism fix plan v2: Vertex Live user simulator

**Project:** Gemini Live Eval Bench  
**Research date:** 23 August 2026  
**Status:** feasibility established; implementation and benchmark qualification plan  
**Documentation boundary:** official Vertex AI / Gemini Enterprise Agent Platform documentation only. No Google AI Studio documentation was used.  
**Non-negotiable benchmark boundary:** the Live API model under test remains `gemini-live-2.5-flash-native-audio` and is not modified by this work.

## Executive decision

Yes: the current stateless text-brain plus Gemini TTS caller can be replaced by a second, independent Vertex Live API session that listens to the evaluated agent's actually played audio and generates the simulated caller's audio natively. This is technically supported by the current `google-genai` SDK and was validated end-to-end in `account-pocs`, `us-central1`.

It must not be implemented as a simple TTS adapter swap. The scientifically defensible design is:

1. Keep the evaluated-agent session fixed and isolated.
2. Create a second Live session solely for the caller simulator.
3. Keep the scenario decision tree in a deterministic harness-owned state machine.
4. Give the simulator only its current permitted action through a declared function tool.
5. Stream only audio that the caller could actually have heard into the simulator.
6. Treat Live-session memory as conversational context, never as the canonical scenario state.
7. Retain the existing TTS simulator as a versioned control backend until the Live simulator passes behavioral, causal, naturalness, repeatability, and cost gates.

The user-facing choice should initially be **simulator backend and voice**, not an unsupported list of Live model IDs:

- `Gemini TTS — legacy/control`
- `Gemini Live native — controlled` (recommended candidate after qualification)
- `Gemini Live native — naturalistic research mode` (not a headline benchmark condition)
- one of the 30 documented Live voices, plus language and locale

The current official GEAP documentation lists only `gemini-live-2.5-flash-native-audio` as the supported Live model. Although two preview IDs accepted connections in `account-pocs`, they are not listed on the official model page and showed inconsistent function-following behavior in probes. They must not be advertised as supported choices or used in headline scores.

## 1. What was verified

### 1.1 Official Vertex/GEAP model support

The current [GEAP Live API model page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api) lists `gemini-live-2.5-flash-native-audio` as the supported and recommended native-audio Live model. It documents a stateful WebSocket session, 16-bit little-endian PCM input at 16 kHz, 24 kHz PCM output, native audio, VAD, transcriptions, tool use, affective dialog, and proactive audio.

Therefore:

- A second session using the same supported model ID can have a completely separate caller persona, scenario context, voice, tools, and state.
- “Another model” can safely mean another isolated model **session/role**.
- It cannot yet mean a production menu of several officially supported Vertex Live model IDs.

The SDK connection path is the official Vertex path shown in the [Google Gen AI SDK Live tutorial](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/get-started-sdk): `genai.Client(vertexai=True, project=..., location=...)` followed by `client.aio.live.connect(model=..., config=...)`. No API key or AI Studio endpoint is required or proposed.

### 1.2 Selectable voice support

The official [voice and language configuration page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-language-voice) documents 30 prebuilt voices and locale selection through `SpeechConfig`, `VoiceConfig`, and `PrebuiltVoiceConfig`.

Documented voice names are:

`Zephyr`, `Kore`, `Orus`, `Autonoe`, `Umbriel`, `Erinome`, `Laomedeia`, `Schedar`, `Achird`, `Sadachbia`, `Puck`, `Fenrir`, `Aoede`, `Enceladus`, `Algieba`, `Algenib`, `Achernar`, `Gacrux`, `Zubenelgenubi`, `Sadaltager`, `Charon`, `Leda`, `Callirrhoe`, `Iapetus`, `Despina`, `Rasalgethi`, `Alnilam`, `Pulcherrima`, `Vindemiatrix`, and `Sulafat`.

This gives the product a real, official choice surface even while the supported model ID remains fixed. The run must snapshot the selected voice and locale so a later default change cannot alter an already-created benchmark.

### 1.3 State and decision-tree control in the current SDK

The repository is pinned to `google-genai==2.11.0`. Local SDK inspection confirms the Live session exposes the controls needed for a harness-driven simulator:

| SDK surface | Intended bench use | Decision |
|---|---|---|
| `LiveConnectConfig.system_instruction` | Stable caller persona, invariants, safety rules, and tool protocol | Use at connection setup |
| `LiveConnectConfig.tools` | Declare the scenario-controller functions | Use; declarations are fixed for the session |
| `AsyncSession.send_realtime_input(...)` | Stream caller-heard agent PCM; send explicit activity boundaries | Use for the audio bridge |
| `AsyncSession.send_tool_response(...)` | Return the authoritative current decision node/action | Use as the primary state injection path |
| `AsyncSession.send_client_content(...)` | Add incremental context or a safe-boundary state update | Supported, but secondary |
| input/output audio transcription | Audit what the simulator heard and intended to say | Enable |
| explicit VAD signals | Reproducible controlled turn boundaries | Default for controlled mode |
| automatic VAD | More organic floor exchange | Naturalistic research mode only |
| session resumption | Recover a broken WebSocket without losing conversational context | Use with privacy/retention controls |
| context-window compression | Extend unusually long calls | Not needed for normal eval calls; avoid history loss |
| affective dialog / proactive audio | Emotion-sensitive delivery, listening/backchannels | Optional research axes; not default |

The official [capabilities and tool-use page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-gemini-capabilities) states that function declarations are supplied when the session is configured, the application executes the requested function, and the result is returned through a tool response. The official [best-practices page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/best-practices) specifically recommends prompt chaining with a `get_next_prompt` function. That pattern maps directly to an EVA-style decision tree.

The newer [session and context management page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/start-manage-session) also documents incremental system-role content updates. A live account probe confirmed that a session changed from a `NODE ALPHA` instruction to `NODE BETA` and followed the new state. However, the response carried an interruption indication in that probe, and the general Live reference is more conservative about setup-time system instructions. Mid-session system updates should therefore be an optimization or recovery mechanism, not the canonical decision-tree channel.

### 1.4 End-to-end account probes

Small controlled probes were run through Vertex in `account-pocs`, `us-central1`, using `google-genai`, ADC, and `vertexai=True`.

#### Dual-Live audio bridge

One Live session generated an agent utterance. Its 24 kHz output was resampled to 16 kHz and paced in 20 ms chunks into a second Live session. The simulator called its harness tool, received the current scenario action, and emitted caller audio. Its output transcript was semantically correct:

> Hi, the restaurant, Sharma Bhojanalay, closed about 15 minutes ago. I need to be released from this order.

This confirms all critical links: native agent audio input, simulator audio understanding, function calling, deterministic state return, and native caller audio output.

#### Multi-turn state adaptation

The same simulator session handled a two-step scenario. It first reported a closed restaurant and supplied one order ID. After the harness changed the authoritative node, it asked for a helper on a different order and included the new weight. The simulator called the state tool on each turn and adapted without reconnecting.

#### Measured response timing

In the controlled probe:

- agent audio duration: approximately 1.91 s;
- simulator activity end to tool call: approximately 505 ms;
- tool response to first caller audio: approximately 819 ms;
- simulator activity end to first caller audio: approximately 1.32 s.

This is workable for some service-call turns, especially where a human would pause to retrieve information, but it is too slow for acknowledgments and fast confirmations. Latency therefore needs to be treated as a staged pipeline and measured by action type, not hidden inside one “turn gap” number.

#### Account-visible preview probes

Connection probes succeeded for these IDs:

- `gemini-live-2.5-flash-native-audio`
- `gemini-3.5-flash-live-preview`
- `gemini-3.5-flash-lite-live-preview`

But only the first is listed on the official GEAP Live model page. In one functional probe, `gemini-3.5-flash-live-preview` heard the question but ignored the mandatory state tool. The lite preview called the tool and rendered the requested ID. One probe is not certification, but the divergent result is enough to reject either preview as a default or official option.

If product research needs them, previews may be exposed only when all of the following are true:

- the model is reachable in the selected project/region at run creation;
- an automated capability suite passes audio input/output, transcription, tool calling, interruption, and multi-turn state tests;
- the UI labels it `experimental_account_preview`;
- the run is excluded from headline and longitudinal comparisons;
- the exact ID and capability-test version are stored in the manifest.

## 2. Why Live native audio helps—and what it does not fix by itself

The earlier research report, [voice-realism-research-report.md](./voice-realism-research-report.md), establishes that the current stitched impression is mainly a causal and interactional problem, not merely a TTS waveform problem.

A persistent Live caller can improve:

- voice and prosodic continuity across turns;
- adaptation to the agent's actual voice, pacing, hesitations, and emotion;
- coarticulation within an utterance;
- contextual delivery of numbers, repairs, uncertainty, and frustration;
- incremental listening rather than reasoning only from a completed text transcript;
- naturally generated breaths, timing, and discourse particles where the model produces them;
- elimination of the separate asynchronous text-brain → stateless-TTS reset on each turn.

It does **not** automatically solve:

- disclosure of future scenario facts;
- causal leakage from unplayed agent audio;
- deterministic branch control;
- reproducibility;
- physically coherent recording perspective;
- crowded ambience, channel effects, echo, and packet loss;
- simulator behavioral drift;
- correlation bias from using the same model family on both sides;
- the extra latency and cost of a second stateful Live session.

If the entire scenario tree is placed in the simulator prompt and the model is merely told to “act natural,” it can still anticipate future branches, over-cooperate, invent facts, or optimize for the agent. A better voice would make the invalid simulation sound more convincing, not make it valid.

## 3. Target architecture

```text
                         deterministic benchmark harness
                  ┌─────────────────────────────────────────┐
                  │ scenario policy graph / canonical state │
                  │ evaluated-agent mock DB / event ledger  │
                  │ causality, timing, perturbation controls│
                  └──────────────┬──────────────────────────┘
                                 │ get_next_caller_action
                                 │ tool response
                                 ▼
┌─────────────────────┐  played/heard PCM  ┌────────────────────────┐
│ fixed Live agent    │ ─────────────────► │ Live caller simulator  │
│ under test          │  24k→16k, 20 ms    │ separate Vertex session│
│ model/config locked │ ◄───────────────── │ selected voice/locale  │
└─────────┬───────────┘  caller PCM 24k→16k└───────────┬────────────┘
          │ tool calls                                 │ transcription/
          ▼                                            │ usage/events
 deterministic mock DB                                 ▼
          │                                      simulator validation
          └──────────────────► immutable trial artifacts
```

### 3.1 Two sessions, two roles, no shared context

The evaluated agent and caller simulator must be created as separate WebSocket sessions. They must not share system instructions, tools, session-resumption handles, or message history.

The evaluated-agent session remains the existing fixed session. The simulator session receives a caller-specific instruction and simulator-controller tools. The agent model never sees simulator control metadata.

### 3.2 The simulator listens to playout truth

The current worker captures exact played agent quanta in the `PlayoutQueue` callback. That callback is the correct source for the simulator, because it excludes audio that was generated but flushed before the caller could hear it.

The bridge must be:

1. agent native PCM at 24 kHz;
2. downlink/caller-heard rendering, if that condition is in scope;
3. record the exact heard quantum and timestamp;
4. resample to 16 kHz;
5. stream on the continuous 20 ms simulator input grid.

Never send the server-complete output transcript or an unplayed PCM tail as if it were heard. A text transcript may be used for audit or deterministic classifiers, but substantive simulator content must be bounded by `last_actually_heard_ms`.

### 3.3 Harness-owned scenario state

Compile each EVA-style decision tree into a `SimulatorPolicyGraph`. A node should contain behavior, not a fully authored sentence:

```text
node_id
entry condition / observed event
caller dialogue act
facts that MUST be disclosed now
facts that MAY be disclosed now
facts forbidden until later
repair policy and attempt count
affect/patience delta
turn-taking permission
valid outgoing transitions
terminal reason, if any
```

At runtime, maintain a versioned `SimulatorState`:

```text
state_version
current_node
fulfilled_goals
known_and_disclosed_entities
repair_counts
patience / affect / urgency
last_actually_heard_ms
pending_caller_action
environment_cursor
terminal_status
transition_reason
```

The model never owns this object. The worker advances it from auditable facts: played/heard content, evaluated-agent tool results, the deterministic mock DB, and validated caller actions.

### 3.4 Function protocol

Declare all simulator functions at connection setup. The minimal P0 tool is:

```text
get_next_caller_action(
  observed_agent_summary,
  perceived_problem,
  requested_action_type
) -> {
  state_version,
  action_id,
  dialogue_act,
  must_say,
  may_say,
  forbidden,
  affect,
  delivery_constraints,
  can_end_call
}
```

The arguments are useful as model observations but are not trusted as state. The server validates them against the actual heard ledger and DB state. The return value reveals only the current action—never private future branches.

Optional functions are:

- `request_repair(reason, entity)` for a model that genuinely could not hear a required entity;
- `request_end_call(reason)`; the harness decides whether the ending is valid;
- `report_channel_problem(kind)` for packet loss or noise conditions.

Do not give the simulator tools that mutate the evaluated agent's scenario database. Only the evaluated agent's tool calls may do that.

After simulator output, use output transcription and audio-language validation to attach the actual spoken realization to `action_id`. Commit the action only if it is permitted and its required content was spoken. Otherwise regenerate or invalidate the trial, following EVA-Bench's simulator-gating philosophy.

### 3.5 Context injection hierarchy

Use state channels in this order:

1. **Setup system instruction:** immutable persona, locale, conversation rules, no-future-facts rule, and function protocol.
2. **Function response:** current branch action and dynamic state. This is canonical.
3. **Normal Live audio history:** prosody and local conversational memory.
4. **Incremental system-role update:** safe-boundary recovery or optimization only.
5. **Session resumption:** transport recovery, not a replacement for canonical state.

Avoid relying on undocumented SDK fields as benchmark-critical behavior, even if present in the installed package. In particular, do not build the design around a locally visible `HistoryConfig` field until it is documented for this Vertex surface.

### 3.6 Agent Platform Sessions

GEAP [Sessions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions) distinguish event history, temporary session state, and cross-session memory. The [ADK session-state guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions/manage-with-adk) supports initial state and state deltas, and the [Sessions API guide](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions/manage-with-api) supports creating sessions and appending events.

These services are not required in the simulator's hot path. The repository already has a deterministic database and event log, which are faster and easier to version for benchmark replay. Managed Sessions can be added later as an asynchronous event mirror with a short explicit TTL, especially if multiple services need to inspect the state. They should not be used as an LLM memory substitute or as the source of truth for branch decisions.

Likewise, the [Agent Runtime bidirectional-streaming surface](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/bidirectional-streaming) is currently a preview path. Moving the simulator into it would add a preview dependency and network hop without solving a P0 requirement. Keep the existing Cloud Run orchestrator topology for the first qualified release.

## 4. Product configuration

### 4.1 Lock the agent under test

The current `LiveModelId` schema and onboarding UI allow three evaluated-agent model IDs. That conflicts with the stated benchmark contract. Replace this with an `AgentUnderTestModel` constrained to the single fixed value, render it read-only in the UI, and store its configuration hash in every trial manifest.

This lock should cover:

- model ID;
- region;
- response modality and audio format;
- system instruction hash;
- tool declarations hash;
- VAD/generation settings that define the benchmark release.

Voice or system-instruction A/B arms may still be benchmark inputs when explicitly intended, but the underlying Live model ID must not change.

### 4.2 Add a separate simulator configuration

Suggested schema:

```python
class SimulatorConfig(StrictModel):
    backend: Literal["gemini_tts", "gemini_live_native"]
    model: Literal["gemini-live-2.5-flash-native-audio"]
    support_tier: Literal["official", "experimental_account_preview"] = "official"
    voice: LiveVoiceName = "Kore"
    language_code: str = "en-US"
    interaction_mode: Literal["controlled", "naturalistic"] = "controlled"
    vad_mode: Literal["explicit", "automatic"] = "explicit"
    state_driver: Literal["function_tool"] = "function_tool"
    affective_dialog: bool = False
    proactive_audio: bool = False
    temperature: float | None = None
    seed: int | None = None
    simulator_release: str
```

For the TTS backend, retain its existing brain model, voice-profile, and humanization fields in a backend-specific block. Reject irrelevant combinations instead of silently ignoring them.

The entire resolved config, not just a config ID, should be copied into the `Run` and then into each queue message or immutable referenced snapshot. Hash it in the trial manifest.

### 4.3 Run designer

Add a “Caller simulator” card with:

- backend selector;
- voice preview/name and language;
- controlled vs naturalistic mode;
- a plain-language explanation of reproducibility and cost;
- official/experimental support badge;
- expected Live connection count per trial;
- feature warnings if affective or proactive audio is enabled.

The default before qualification remains TTS. After the validation gates pass, `Gemini Live native — controlled` can become the recommended default for perceptual realism. Naturalistic mode remains an explicit experimental axis.

For fair A/B agent comparisons, all agent arms in a run must use the same simulator config and paired scenario seeds. Do not compare headline scores across simulator releases or backends without a bridge study.

## 5. Controlled and naturalistic modes

### 5.1 Controlled mode: benchmark candidate

Use explicit activity start/end, function-gated state, and harness-controlled turn opportunities. Disable affective dialog and proactive audio by default. This produces the cleanest attribution and lets the bench record why every branch and interruption occurred.

For ordinary turn completion:

1. stream played agent audio continuously;
2. close the simulator input activity at the causal turn boundary;
3. service `get_next_caller_action`;
4. receive caller audio and output transcription;
5. apply the existing uplink perturbation chain;
6. stream it to the fixed evaluated agent;
7. gate and commit the caller action.

For tool latency, use the state tool only at substantive decision points. Stable persona and already-disclosed state stay in session context. Acknowledgments and channel checks may use preauthorized action classes. Instrument this rather than hiding it with future-audio prefetch.

Controlled barge-in needs a dedicated later milestone. At a causally eligible heard prefix, close the simulator input activity and let it begin the authorized interrupt while the evaluated agent's already-playing downlink may continue. Do not feed an unplayed tail early. The overlap ledger must record what was audible to each side, and incoming audio must not inadvertently cancel the simulator utterance. Until this is validated, headline Live-simulator trials should use complete-turn exchanges, while scripted interruption robustness remains a separately labeled condition.

### 5.2 Naturalistic mode: research condition

Use automatic VAD and allow the simulator to make more timing decisions from live audio. Affective dialog and proactive audio can be enabled as explicit factors. The official docs caution that these capabilities are preview-like/behaviorally less predictable, and proactive listening also changes billing.

This mode is useful for:

- ecological naturalness studies;
- spontaneous backchannels;
- model-led interruption and repair;
- stress-testing the fixed agent against less controlled callers.

It should not define the headline benchmark until repeated trials show acceptable branch fidelity and variance. Its scores must be reported separately from controlled mode.

## 6. Latency design

The current simulator conflates three clocks: semantic decision readiness, TTS asset readiness, and conversational launch. Live native audio removes the separate full-utterance TTS job but still has listening, tool, and first-audio latency.

Record at least:

- last actually heard agent quantum → simulator activity end;
- activity end → function call;
- function response → first simulator audio;
- causal decision point → caller onset;
- caller first audio → evaluated agent receipt;
- overlap duration and flushed/unheard bytes;
- reconnect/resumption delay.

Optimization order:

1. Return a compact tool payload and avoid sending the full tree.
2. Keep invariant persona/state in setup context.
3. Call the tool only when a branch or substantive action must be selected.
4. Resolve the next deterministic node as soon as the agent's heard prefix or mock-tool result makes it knowable.
5. Permit planning from that heard prefix, never from a server-complete future tail.
6. Consider a safe-boundary incremental state update only after it is tested not to cancel audio.

Do not optimize by restoring the current full-transcript prefetch. A smaller honest delay is preferable to a fast, clairvoyant caller. Latency acceptance should be dialogue-act-specific: acknowledgments should be fast; identifier retrieval or a dispreferred response can legitimately take longer.

## 7. Acoustic and artifact design

The Live caller should replace the caller's cognitive/audio generator, not the existing perturbation controls. Its 24 kHz output should be resampled into the 16 kHz uplink and then pass through the same deterministic scene, noise, telephony, drop, and echo stages as the TTS control.

Maintain separate truth and review artifacts:

- exact PCM sent to the evaluated agent;
- raw PCM received from the evaluated agent;
- exact PCM sent to the simulator;
- raw PCM received from the simulator;
- input/output transcriptions from both sessions;
- tool calls/responses, activity, interruption, cancellation, and usage events;
- `network_recording.wav` for a dual-leg call-recorder perspective;
- `caller_room.wav` only when a physically coherent microphone renderer exists;
- `diagnostic_stereo.wav` for debugging.

The simulator must receive the caller-heard downlink, while judges continue to receive the correct metric-specific truth channel. A prettier master must never feed back into the evaluated agent or replace raw evidence.

## 8. Evaluation validity and qualification

Using the same Live model family as both caller and agent creates a correlated-interlocutor risk. It may understand its own speaking style unusually well or converge on model-native interaction conventions. Mitigate this with:

- the existing TTS cascade as a control;
- human-recorded canonical branch clips for calibration cases;
- human listening studies;
- multiple voices/locales/personas;
- simulator corruption gates;
- future cross-family simulators only when officially supported and certified;
- no use of the simulator model as the final judge of itself.

### 8.1 Simulator gates

Every trial should pass:

1. valid ending;
2. current-node/action adherence;
3. no premature fact disclosure;
4. no invented entity or policy;
5. audio-language fidelity against the authorized action;
6. causal-boundary check: no reply depends on unheard audio;
7. voice continuity and gross audio integrity;
8. tool-protocol validity.

Regenerate only simulator failures. Keep the original failed artifact for rate reporting. EVA-Bench reported material simulator regeneration due primarily to behavioral drift; the simulator is part of the measuring instrument and its failure rate must remain visible.

### 8.2 Bridge study

Before changing the default, run a paired study:

- representative single-turn, multi-turn, adversarial, repair, entity-heavy, noisy, and degraded scenarios;
- same fixed evaluated-agent config;
- same scenario IDs and paired seeds;
- TTS control vs Live controlled caller;
- at least enough repeats to estimate simulator-failure and score variance by scenario class;
- a human ABX or preference study using blinded, loudness-matched review masters.

Primary acceptance criteria:

- zero causal-boundary violations in the test suite and audited sample;
- branch/action fidelity at least as good as the TTS control;
- no statistically meaningful loss in audio-language fidelity;
- significantly better human naturalness preference;
- no unacceptable increase in invalid-trial rate;
- run-to-run variance understood and reported;
- response-onset distributions plausible by dialogue act;
- no change to the evaluated-agent model/config hash;
- usage and cost reconciled for both Live legs.

Do not merge old and new backend scores into one longitudinal series. Publish a simulator-release boundary and overlap both backends for at least one benchmark release.

## 9. Cost, quota, and concurrency

As of this research date, the official [GEAP generative AI pricing page](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing) lists Gemini 2.5 Flash Live audio at $3 per million input tokens and $12 per million output tokens. It also notes that accumulated session context is billed across turns. A Live caller therefore introduces a second stateful usage curve, not a flat TTS-per-minute charge. The implementation must treat the linked price page or a deployment-owned rate card as authoritative because prices can change.

Extend usage records with a leg label:

- `agent_under_test`;
- `user_simulator`;
- optional text/TTS control costs.

Collect usage metadata from both sessions and reconcile them independently. The estimator should model the simulator's own input audio, output audio, system/tool context, turn count, and context re-billing. The current single `sim_usd_per_minute` field is insufficient for the Live backend.

The current governor holds one `live_sessions` slot for an entire trial. A Live-native caller uses two actual Live connections. Add either weighted acquisition or separate pools:

```text
trial_concurrency: 1 token per trial
live_connection_slots: 1 for TTS trials, 2 for Live-simulator trials
tts_qps: only for the TTS backend
```

Production currently has `GOVERNOR_LIVE_CAP=1`. That still serializes trials, but the monitor would underreport real connections if unchanged. Cloud Run scaling can multiply per-instance local governors, so maximum instances × connections per trial must be included in the quota calculation.

## 10. Repository implementation map

All changes must preserve the existing dirty worktree and be delivered in small, testable commits.

### Phase 0 — benchmark lock and contracts

- `libs/schemas/src/eval_schemas/agent_config.py`
  - constrain the evaluated-agent model to the fixed official value;
  - separate agent voice/config A/B fields from model selection.
- new `libs/schemas/src/eval_schemas/simulator_config.py`
  - backend-specific validated simulator configuration;
  - documented 30-voice enum or centrally generated allowlist;
  - simulator release/version field.
- `libs/schemas/src/eval_schemas/run.py`
  - add immutable `simulator_config` snapshot and hash.
- `services/api/src/api/models.py` and persistence layer
  - accept/return the resolved simulator config;
  - validate official versus experimental support tier.
- `services/orchestrator/src/orchestrator/fanout.py`
  - include simulator snapshot/reference and deterministic per-trial seed.

Exit criterion: the evaluated model cannot be changed through API or UI, and old runs deserialize through an explicit migration/default.

### Phase 1 — deterministic simulator controller

- new `services/trial-worker/src/trial_worker/simulator/state.py`
  - compile scenario decision trees into policy nodes;
  - hold event-sourced canonical state;
  - expose read-only next-action resolution.
- new `services/trial-worker/src/trial_worker/simulator/tools.py`
  - GenAI function declarations and validated responses.
- tests for every scenario transition, premature disclosure, repair, ending, and malformed tool call.

Exit criterion: the same event sequence and seed produces the same authorized action sequence without calling any model.

### Phase 2 — Live simulator adapter

- new `services/trial-worker/src/trial_worker/simulator/live_native.py`
  - build a separate Vertex Live config;
  - connect through the existing regional `google-genai` client;
  - stream 20 ms heard-audio quanta;
  - service simulator functions;
  - expose caller PCM, transcription, interruptions, usage, and resumption events.
- new simulator factory/registry so TTS and Live implement a common streaming protocol.
- fakes that reproduce tool-only turns, audio turns, interruption, cancellation, reconnect, and malformed responses.

Exit criterion: repeatable local integration tests plus a guarded `account-pocs` smoke test produce correct multi-turn caller audio.

### Phase 3 — causal duplex worker

- refactor `services/trial-worker/src/trial_worker/worker.py` around a heard-prefix/event ledger;
- fan actual playout quanta from `AgentPlayoutTap` to the simulator bridge;
- remove the Live backend from the full-transcript `_prepare_reply` path;
- preserve the TTS path as the control backend;
- add dual-session lifecycle and independent reconnect handling;
- ensure agent flush immediately prevents its tail reaching the simulator;
- tag every bus event with source leg, state version, and causal boundary.

Exit criterion: tests prove no unplayed bytes or future transcript can affect a simulator action.

### Phase 4 — recorder, validation, and metrics

- add raw simulator input/output channels and session events to the manifest;
- add action-fidelity, premature-disclosure, causal-leakage, and simulator-tool gates;
- derive turn timing from actual audio/activity events;
- add naturalness-study export and simulator invalid-rate reporting;
- keep metric truth separate from review masters.

Exit criterion: a failed simulator cannot silently become an evaluated-agent failure.

### Phase 5 — UI, estimate, governor, and observability

- `web/src/api/types.ts`
  - remove the evaluated-agent preview model union;
  - add simulator types and supported voices.
- `web/src/screens/OnboardingWizard.tsx`
  - show the evaluated model as fixed/read-only.
- `web/src/screens/RunDesigner.tsx`
  - add the caller-simulator card and warnings.
- `libs/aggregation/src/eval_aggregation/costmodel.py` and `web/src/lib/cost.ts`
  - price both Live legs separately.
- `services/orchestrator/src/orchestrator/governor.py`
  - implement weighted Live-connection capacity and expose accurate headroom.
- monitor UI
  - show both connection states, latency stages, simulator invalidations, and usage by leg.

Exit criterion: the UI cannot create a misleading or unpriceable run.

### Phase 6 — qualification and release

- deploy behind `SIMULATOR_LIVE_ENABLED=false` first;
- run schema migrations and inactive-path tests;
- enable for internal canary runs only;
- run the paired bridge study;
- approve a `simulator_release` only after the gates pass;
- retain one-click rollback to TTS for new runs; never mutate running runs.

Exit criterion: a versioned release note declares whether Live controlled is a benchmark default, experimental option, or rejected candidate.

## 11. Deployment feasibility on `account-pocs`

The current production topology is suitable for P0:

- Cloud Run services for API, web, and orchestrator;
- trial worker hosted in the orchestrator process;
- Cloud SQL, Pub/Sub, and GCS artifacts;
- `GOOGLE_CLOUD_PROJECT=account-pocs`;
- regional Live endpoint in `us-central1`;
- orchestrator service account already has `roles/aiplatform.user`;
- deployed code already uses Vertex clients, and the live probes succeeded under the account's current credentials.

No AI Studio API key, endpoint, or SDK path is needed. No new service is required for the first release. The main operational changes are a second Live WebSocket per Live-simulator trial, accurate connection governance, additional usage/artifact volume, and longer cleanup/resumption logic.

Before production enablement, verify:

- the Cloud Run request/task timeout exceeds maximum trial plus cleanup;
- graceful shutdown closes both sessions and finalizes recorders;
- max instances × two Live sessions remains within project quota and budget;
- log redaction covers scenario entities and transcripts;
- session-resumption retention is accepted by the data policy;
- feature flags and migrations are backward compatible;
- the fixed agent config hash matches the prior benchmark release.

No deployment was performed during this research stage. The correct next deployment is an inactive-path canary after Phases 0–3, not a direct replacement of the production TTS caller.

## 12. Rejected shortcuts

| Shortcut | Why it is rejected |
|---|---|
| Replace `GeminiTtsAdapter` with a one-shot Live request per turn | Recreates the same turn-boundary identity reset and loses continuous listening |
| Put the complete decision tree in the system prompt | Enables future-fact leakage and makes branch adherence unauditable |
| Let the Live simulator own scenario state | Model context is probabilistic and cannot be canonical benchmark state |
| Feed the completed agent transcript to make replies fast | Restores causal leakage from unheard/flushed audio |
| Enable affective/proactive features by default | Increases variance and preview-behavior risk before qualification |
| Offer account-visible preview models as normal choices | They are absent from the official supported-model page and showed inconsistent tool behavior in probes |
| Move P0 to Agent Runtime bidirectional streaming | Adds a preview dependency and network hop without a required benefit |
| Drop TTS immediately | Removes the control needed to measure score drift, model-family bias, and simulator regressions |
| Treat a natural-sounding master as evaluation truth | Presentation processing can hide or create artifacts and must remain derivative |

## 13. Final recommended release sequence

1. **Immediately lock the evaluated model** to `gemini-live-2.5-flash-native-audio` in schema and UI.
2. **Add a separate simulator configuration** with TTS control and Live-native controlled backends plus the documented voice list.
3. **Implement the harness-owned policy graph and function protocol** before writing the audio bridge.
4. **Build the second Live session** using only the regional Vertex `google-genai` path.
5. **Wire it to actually played audio**, not completed transcripts or queued tails.
6. **Ship inactive and canary it** on `account-pocs` with complete dual-leg telemetry.
7. **Run the paired bridge/naturalness study** and report simulator invalid-rate, causality, latency, variance, cost, and human preference.
8. **Promote only the controlled mode** if it passes; keep naturalistic mode and undocumented preview models experimental.
9. **Preserve TTS for one overlap release** and never merge scores across simulator-release boundaries without recalibration.

This path improves the experience users are complaining about while preserving the benchmark's most important property: any observed change is caused by the harness condition, not by silently changing the Gemini Live model being evaluated.

## Official Vertex/GEAP sources

- [Live API model overview](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api)
- [Get started with the Google Gen AI SDK](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/get-started-sdk)
- [Configure Gemini capabilities and function calling](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-gemini-capabilities)
- [Configure voice, language, and VAD](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/configure-language-voice)
- [Start and manage Live API sessions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/start-manage-session)
- [Live API best practices](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/best-practices)
- [Live API protocol reference](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/multimodal-live)
- [Agent Platform Sessions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions)
- [Manage Sessions with ADK](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions/manage-with-adk)
- [Manage Sessions with API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/sessions/manage-with-api)
- [Agent Runtime bidirectional streaming](https://docs.cloud.google.com/gemini-enterprise-agent-platform/scale/runtime/bidirectional-streaming)
- [GEAP generative AI pricing](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing)

## Research foundation

- [EVA-Bench v2](https://arxiv.org/html/2605.13841v2)
- [Voice realism research report for this repository](./voice-realism-research-report.md)
