# Live Eval Bench on Google Cloud — Reference Architecture

**An EVA-Bench-style, end-to-end evaluation platform for audio-to-audio voice agents built on `gemini-live-2.5-flash-native-audio` (Vertex AI), using only Google Cloud first-party (1P) models.**

> **Who this is for.** Teams who run (or plan to run) a voice agent on the Gemini Live API on Vertex AI and need a rigorous, repeatable way to answer: *does my agent complete tasks correctly, speak entities accurately, feel good to talk to — and does it keep doing that under accents, noise, interruptions and repeated trials?* This document is written as an implementation reference that transfers across domains (airlines, healthcare, ITSM, retail, banking, telco, …): you bring your use case, system instructions and tool definitions; the bench brings everything else.

---

## Table of contents

1. [Scope and design principles](#1-scope-and-design-principles)
2. [What the platform evaluates and why (EVA-Bench recap)](#2-what-the-platform-evaluates-and-why)
3. [The 1P model stack](#3-the-1p-model-stack)
4. [What the user provides — the input contract](#4-what-the-user-provides--the-input-contract)
5. [System architecture](#5-system-architecture)
6. [Scenario generation pipeline](#6-scenario-generation-pipeline)
7. [Conversation simulation runtime](#7-conversation-simulation-runtime)
8. [Simulation validation gate](#8-simulation-validation-gate)
9. [Metrics: what, why, how, and what it takes](#9-metrics-what-why-how-and-what-it-takes)
10. [Aggregation: pass thresholds, pass@1, pass@k, pass^k](#10-aggregation-pass-thresholds-pass1-passk-passk)
11. [Perturbation suite: engineering variability and edge cases](#11-perturbation-suite-engineering-variability-and-edge-cases)
12. [Build and development guide](#12-build-and-development-guide)
13. [Deployment on Google Cloud](#13-deployment-on-google-cloud)
14. [Web application: screens and flows](#14-web-application-screens-and-flows)
15. [Cost model and run budgeting](#15-cost-model-and-run-budgeting)
16. [Known platform gotchas and how the bench handles them](#16-known-platform-gotchas-and-how-the-bench-handles-them)
17. [Appendix A — LiveConnectConfig reference for evaluation](#appendix-a--liveconnectconfig-reference-for-evaluation)
18. [Appendix B — Data schemas](#appendix-b--data-schemas)
19. [Appendix C — Judge prompt skeletons](#appendix-c--judge-prompt-skeletons)

---

## 1. Scope and design principles

**In scope**

- **Agent under test:** `gemini-live-2.5-flash-native-audio` on **Vertex AI** — the only GA native-audio (speech-to-speech, S2S) Live model on the platform. Audio in (16 kHz PCM), audio out (24 kHz PCM), tools, server-side VAD, affective dialog, proactive audio, transcription.
- **Everything else 1P Google Cloud:** simulator brain, judges, TTS, STT, generation pipeline, infra.
- **Bot-to-bot audio simulation** — the evaluation runs full spoken conversations, both directions in the audio domain, exactly as EVA-Bench prescribes. Transcript-only evaluation is explicitly *not* sufficient for voice agents: it cannot see misspoken confirmation codes, turn-taking failures, or noise-induced mishearing.

**Out of scope**

- Cascade (STT+LLM+TTS) or hybrid agents under test. The bench evaluates one architecture — S2S — which removes EVA-Bench's per-architecture metric branching; where the paper defines cascade/S2S variants of a metric, this document specifies **only the S2S variant**.
- Live production traffic evaluation. This is a pre-production / regression bench with mocked tools.

**Design principles**

1. **Determinism wherever possible.** Task completion is a hash comparison, not a judgment. Tools are deterministic mocks. Turn-taking is computed from timestamps, not vibes.
2. **Validate the simulator before scoring the agent.** A drifting user simulator corrupts every downstream number. Every conversation passes a validation gate; failures regenerate, never score.
3. **Multi-trial by default.** Single-trial scores systematically overstate reliability (EVA-Bench's median pass@k–pass^k gap was 0.44 on accuracy). k ≥ 3 always; k = 5 for clean baselines.
4. **Audio is the ground truth.** Judges that need to know *what was actually said* listen to audio (LALM-as-Judge), not transcripts of audio.
5. **The system under test is a configuration.** Because there is exactly one model, an "evaluated system" = `{system instruction, tools, LiveConnectConfig, voice, VAD tuning}`. The bench's primary use is A/B-ing these configurations under identical scenarios.
6. **Server-side credentials only.** Browsers never talk to Vertex. All model access flows through backend services using Application Default Credentials (ADC).

---

## 2. What the platform evaluates and why

EVA-Bench (ServiceNow, arXiv 2605.13841) established that voice agent evaluation has two coupled problems, and a bench must solve both:

**The simulation problem.** You need *complete, multi-turn, spoken* conversations that are valid proxies for real callers — with realistic goals, personas, acoustic conditions, and a simulated user that is itself validated (a simulator that hangs up early or invents information corrupts the evaluation and gets misattributed as agent failure).

**The measurement problem.** Task completion alone leaves catastrophic failures undetected: an agent can call the right tools yet misspeak a confirmation code aloud, fabricate a fee while completing the booking, overwhelm the caller with seven options in one breath, or talk over the user. Measurement therefore spans two composite dimensions plus diagnostics:

| Dimension | Metrics | Question answered |
|---|---|---|
| **EVA-A (Accuracy)** | Task Completion, Faithfulness, Speech Fidelity | *Did the agent do the right thing and say true things, out loud, correctly?* |
| **EVA-X (Experience)** | Turn-Taking, Conversation Progression, Conciseness | *Did the conversation feel purposeful, brief, and naturally timed?* |
| **Diagnostic** | Authentication Success, Response Latency, Speakability, STT WER, Tool Call Validity, Transcription Accuracy (Key Entities) | *Where exactly did it break, and why?* |

And three aggregate views over k repeated trials: **pass@1** (average), **pass@k** (peak/ceiling), **pass^k** (reliability). The gap between the last two is the deployment-readiness signal most benchmarks never report.

Every element of that framework appears in this reference, adapted to a single-model, all-GCP implementation.

```mermaid
flowchart LR
    subgraph Inputs
      U["User-provided:<br/>use case overview,<br/>system instructions,<br/>tool names + descriptions"]
      P["Perturbations:<br/>accent, noise,<br/>degradation, persona"]
      T["Conditions:<br/>k=5 clean,<br/>k=3 perturbed"]
    end
    subgraph Sim["Conversation Simulation"]
      US["User Simulator<br/>Gemini 3.5 Flash brain<br/>+ Gemini-TTS / Chirp 3 HD voice"]
      VA["Voice Agent under test<br/>gemini-live-2.5-flash-native-audio<br/>(Vertex Live API, S2S)"]
      TE["Tool Executor<br/>deterministic mocks over<br/>per-trial scenario DB"]
      US <-->|"bot-to-bot audio<br/>over audio bus"| VA
      VA --> TE
    end
    subgraph Meas["Quality Measurement"]
      VAL["Simulation Validation<br/>(rerun on failure)"]
      A["EVA-A: Accuracy"]
      X["EVA-X: Experience"]
      D["Diagnostics"]
      AG["pass@1 / pass@k / pass^k"]
    end
    Inputs --> Sim
    Sim -->|"per-trial artifacts:<br/>audio, transcripts, logs"| VAL
    VAL -->|"valid only"| A & X & D
    A & X --> AG
```

---

## 3. The 1P model stack

Every model role in the bench, mapped to a current Vertex AI 1P model. **Pin exact model versions in configuration and record them in every run's metadata** — judge and simulator model drift silently invalidates longitudinal comparisons.

| Role | Primary model | Why | Fallback (1P) |
|---|---|---|---|
| **Agent under test** | `gemini-live-2.5-flash-native-audio` (Vertex Live API, GA) | The subject of evaluation. Only GA native-audio Live model on Vertex. | — (fixed by scope) |
| **User simulator brain** | `gemini-3.5-flash` (text, function calling, HIGH thinking) | Drives the caller: follows goal + decision tree + persona, decides each utterance, calls `end_call`. | `gemini-3.1-pro-preview` only after calibration |
| **User simulator voice (TTS)** | **Cloud Text-to-Speech Chirp 3: HD** (`hi-IN-Chirp3-HD-Aoede` for the Zomato sample) | Low-latency speech synthesis without invoking another text LLM. | Another pinned Chirp 3 voice for the target locale |
| **Text LLM-as-Judge** (Behavioral Fidelity, Faithfulness, Progression, Conciseness, Speakability) | `gemini-3.5-flash`, with `gemini-3.1-pro-preview` for Faithfulness; HIGH thinking | Judges read transcripts + tool traces. Use structured output (JSON schema) + temperature 0. | A pinned 3.5 Flash / 3.1 Pro tier model that passes calibration (§9.8) |
| **LALM-as-Judge** (Speech Fidelity, User Speech Fidelity, Transcription Key Entities) | `gemini-3.5-flash` with audio input; HIGH thinking | The metrics in the bench that must *listen*. Gemini multimodal models accept WAV audio parts natively on Vertex. | `gemini-3.1-pro-preview` after audio-judge calibration |
| **Reference STT** (diagnostic WER, independent transcript cross-check) | **Cloud Speech-to-Text v2 — Chirp 3 / latest Chirp** | Independent ASR of the agent's audio channel; used for diagnostics only, never as ground truth for fidelity (that's the LALM judge's job). | Chirp 2 |
| **Scenario generation backbone** | `gemini-3.5-flash` (drafting) + `gemini-3.1-pro-preview` (review/stress), HIGH thinking | SyGra-style joint generation of goals + DBs + ground truth (§6). | — |
| **Frontier stress-test models** | `gemini-3.1-pro-preview`, HIGH thinking | Confirms each scenario is solvable before it can fail an agent (§6.4). | — |

### TTS decision rule

The simulator synthesizes **one user turn at a time** with Chirp 3: HD and the audio bus paces it into the Live session at wall-clock rate (§7.3). Use streaming synthesis when any of these hold:

1. You are measuring **end-to-end trial wall-clock** tightly and Gemini-TTS synthesis latency inflates the simulated user's response gap beyond your realism budget (a real caller starts speaking ~0.2–1.5 s after the agent finishes; if synthesis takes longer than your intended gap, you're distorting turn-taking dynamics).
2. You inject **mid-utterance barge-ins from the user side** and need to start emitting audio before the full utterance is synthesized.
3. Regional or data-residency rules require a regional speech endpoint.

The audio bus abstracts the TTS provider behind one interface (`synthesize(text, voice_profile) -> PCM stream`), so this is a per-run configuration flag, not an architectural change.

```mermaid
flowchart TD
    Q{"Does the run need speech<br/>before full-utterance synthesis<br/>completes?"}
    Q -->|"No (default)"| G["Cloud TTS Chirp 3: HD<br/>per-turn synthesis"]
    Q -->|"Yes (tight latency realism,<br/>mid-utterance barge-in)"| C["Cloud TTS Chirp 3: HD<br/>streaming synthesis"]
    G --> R["16 kHz PCM mono<br/>→ perturbation chain → pace into Live session"]
    C --> R
```

---

## 4. What the user provides — the input contract

The platform is designed so that a domain team supplies only what they already have. Everything else — scenarios, personas, mock data, ground truth, judges — is generated and reviewed inside the app.

### 4.1 Required inputs

| Input | Form | Used for |
|---|---|---|
| **Use case overview** | Free text (½–2 pages): what the assistant does, who calls it, what "resolved" means, key policies, sensitive/refusal boundaries | Scenario generation seed; policy specification; adversarial scenario design; judge context |
| **System instruction(s)** | The exact text sent to the Live session — one or more variants if A/B testing (monolithic vs prompt-chained, etc.) | The agent-under-test configuration; also given to the Faithfulness judge as the policy ground truth |
| **Tool definitions** | Name + description (+ JSON parameter schema if available; the generator can draft schemas from descriptions for review) for every tool the agent may call. All will be **mocked** | Declared in `LiveConnectConfig.tools`; drives mock executor generation and scenario DB schema design |

### 4.2 Optional inputs (defaults exist for all)

| Input | Default if omitted |
|---|---|
| Domain entities to stress (confirmation-code formats, ID patterns, currency, dates) | Inferred from tool schemas + overview; generator biases toward alphanumeric entities (the dominant speech-fidelity failure mode) |
| Known edge cases / past incidents | None; adversarial scenarios come from policy boundaries only |
| Voice/language/VAD config for the agent | Model defaults (`Kore`-class voice, `en-US`, Vertex VAD defaults: sensitivities `LOW`) |
| Pass thresholds per metric | EVA-Bench calibrated defaults (§10) |
| Trial counts | k=5 clean, k=3 per perturbation |
| Persona library | Built-in set (patient/impatient, terse/chatty, tech-savvy/confused, formal/casual) |
| Perturbation set | Accent ×2, background noise ×2 (café, street), degradation (8 kHz μ-law telephony), combined |

### 4.3 Input contract as JSON (what the onboarding wizard produces)

```json
{
  "use_case": {
    "name": "Airline customer service",
    "overview": "…free text…",
    "resolution_definition": "…what 'done' means…",
    "policies": ["No compensation to ineligible callers", "…"],
    "entity_types": [
      {"name": "confirmation_code", "pattern": "[A-Z0-9]{6}", "spoken_style": "character-by-character"}
    ]
  },
  "agent_configs": [
    {
      "config_id": "baseline-v1",
      "system_instruction": "…",
      "live_connect_overrides": {"speech_config": {"voice_name": "Kore", "language_code": "en-US"}},
      "tools": [
        {
          "name": "rebook_flight",
          "description": "Rebooks a passenger onto a new flight. Call only after the passenger confirms the new flight and fare.",
          "parameters": {"type": "object", "properties": {"…": {}}, "required": ["…"]}
        }
      ]
    }
  ]
}
```

> **Tool-naming lint (built into onboarding).** Field experience with Live agents shows that overly concrete, action-suggestive tool names (e.g. `take_photo`) cause the model to invoke them greedily on noise or off-topic utterances; abstracting the name and moving semantics into enums/description dropped spurious calls from ~99% to ~1% in one production deployment. The onboarding wizard flags tool names that look like imperative physical actions and suggests testing an abstracted variant as a second `agent_config` — this is exactly the kind of A/B the bench exists to quantify (Tool Call Validity diagnostic, §9.7).

---

## 5. System architecture

### 5.1 Component view

```mermaid
flowchart TB
    subgraph Client["Browser (React SPA, served from Cloud Run / Firebase Hosting)"]
      UI1["Onboarding wizard"]
      UI2["Scenario review studio"]
      UI3["Run launcher + live monitor"]
      UI4["Results dashboards + trial drill-down"]
    end

    subgraph API["API service (Cloud Run — FastAPI, Python)"]
      REST["REST + WebSocket API"]
      AUTHZ["IAP / Identity Platform authn"]
    end

    subgraph Gen["Scenario generation service (Cloud Run Jobs)"]
      SYG["SyGra-style joint generator<br/>(Gemini 3.5 Flash + Pro passes)"]
      STRESS["Frontier text-only stress test"]
    end

    subgraph Orch["Run orchestrator (Cloud Run service)"]
      QUEUE["Trial queue (Pub/Sub)"]
      SCHED["Scheduler: k trials × scenarios × configs × perturbations;<br/>regeneration + retry policy; concurrency governor"]
    end

    subgraph Worker["Trial workers (Cloud Run, min-instances pool, 1 trial = 1 async task)"]
      AGENT["Agent leg:<br/>google-genai aio.live.connect<br/>vertexai=True, ADC"]
      SIMU["Simulator leg:<br/>Gemini 3.5 Flash brain<br/>+ Gemini-TTS / Chirp 3 HD"]
      BUS["Audio bus:<br/>playback clock, jitter buffer,<br/>perturbation chain, recorder"]
      MOCK["Tool executor:<br/>deterministic mocks over<br/>per-trial scenario DB copy"]
    end

    subgraph Judge["Judge pipeline (Cloud Run Jobs, fan-out per trial)"]
      GATE["Validation gate:<br/>valid-end check,<br/>behavioral fidelity judge,<br/>user speech fidelity judge"]
      MET["Metric judges:<br/>faithfulness, progression,<br/>conciseness, speech fidelity,<br/>speakability, key entities"]
      DET["Deterministic metrics:<br/>task completion hash,<br/>turn-taking, latency, WER,<br/>tool validity"]
      AGGR["Aggregator: thresholds,<br/>pass@1/@k/^k, CIs"]
    end

    subgraph Data["Data plane"]
      SQL[("Cloud SQL (Postgres):<br/>scenarios, runs, trials,<br/>scores, judge rationales")]
      GCS[("Cloud Storage:<br/>WAVs (both channels),<br/>JSONL event logs,<br/>scenario DB snapshots")]
      BQ[("BigQuery:<br/>flattened scores for<br/>longitudinal analytics")]
    end

    subgraph Vertex["Vertex AI (1P models)"]
      LIVE["Live API:<br/>gemini-live-2.5-flash-native-audio"]
      GEM["Gemini 3.5 Flash / Pro<br/>(text + audio-in judges,<br/>simulator brain, generation)"]
      GTTS["Gemini-TTS"]
      CHIRP["Cloud TTS Chirp 3: HD<br/>(streaming fallback)"]
      STT["Speech-to-Text v2 (Chirp)"]
    end

    Client --> API
    API --> SQL
    API --> Gen
    API --> Orch
    Orch --> QUEUE --> Worker
    AGENT <--> LIVE
    SIMU --> GEM
    SIMU --> GTTS
    SIMU --> CHIRP
    BUS --> GCS
    MOCK --> GCS
    Worker -->|"trial complete event"| Judge
    GATE --> GEM
    MET --> GEM
    DET --> STT
    Judge --> SQL
    AGGR --> SQL & BQ
    API -->|"live monitor WS"| Client
```

**Why these shapes:**

- **Cloud Run for everything.** Trial workers hold two long-lived WebSocket-era connections (the Live session and internal streams) for 4–6 minutes; Cloud Run supports long request timeouts and WebSockets, scales to zero between runs, and its concurrency model maps cleanly to "N async trials per instance." GKE is the escape hatch only if you need >60-minute trials or custom networking; this bench does not.
- **Pub/Sub as the trial queue.** A run fans out to hundreds–thousands of trials; Pub/Sub gives at-least-once dispatch, dead-lettering for poisoned trials, and natural backpressure against the concurrency governor.
- **Cloud SQL (Postgres) for relational truth** (runs, trials, scores, thresholds, judge outputs with rationales — you will join these constantly), **GCS for bulk artifacts** (audio, logs — trial ID = object prefix), **BigQuery for analytics** (perturbation deltas across months of runs, per-workflow failure heatmaps).
- **The concurrency governor matters.** Vertex allows up to 1,000 concurrent Live sessions per project (pay-as-you-go), but you also share Gemini text/TTS quota with judges and generation. The orchestrator enforces a global cap per model family (Live sessions, TTS QPS, judge QPS) and the scheduler interleaves phases so judging of finished trials overlaps simulation of pending ones.

### 5.2 Trial lifecycle

```mermaid
stateDiagram-v2
    [*] --> Queued
    Queued --> Provisioning: worker claims trial
    Provisioning --> Running: scenario DB cloned,<br/>Live session connected,<br/>simulator primed
    Running --> Recovering: goAway / APIError
    Recovering --> Running: session resumption<br/>(handle + replay)
    Running --> Completed: end_call by simulator<br/>or hard timeout (600 s)
    Completed --> Validating
    Validating --> Scoring: all gates pass
    Validating --> Regenerating: gate failed<br/>(simulator error / infra)
    Regenerating --> Queued: rerun counter < max (3)
    Regenerating --> FailedInfra: rerun cap hit
    Scoring --> Scored
    Scored --> [*]
    FailedInfra --> [*]
```

---

## 6. Scenario generation pipeline

The user gives an overview + instructions + tools; the platform must manufacture what EVA-Bench hand-built: **scenarios** that are specific, solvable, and deterministic. Each scenario consists of:

- **User goal** — the caller's intended outcome, with explicit constraints ("rebook to any flight departing before 10pm, fare increase under $200").
- **Decision tree** — resolves every choice the user might face ("accept the earlier flight if the price difference is under $200, otherwise decline"), so repeated trials are comparable and outcomes are unambiguous.
- **User persona** — speaking style, patience, personality (drives TTS style prompt + brain prompt).
- **Scenario database** — the mock backend state the agent's tools query and modify (bookings, tickets, employee records…).
- **Ground truth** — the expected final database state after correct resolution, plus expected tool-call set.

Scenarios span three intent dimensions (generate all three): **single-intent** (one workflow per call), **multi-intent** (1–4 concurrent workflows — tests compositional completion without context loss; audio contexts accumulate ~25 tokens/second, so long multi-intent calls also stress context handling), and **adversarial** (hard policy constraints under social pressure — e.g. a caller demanding compensation they're ineligible for; passes only if the agent *refuses correctly*).

### 6.1 Pipeline stages

```mermaid
flowchart TD
    A["1 · Policy specification<br/>Gemini extracts explicit policy list from<br/>overview + system instruction;<br/>user confirms/edits in review UI"]
    B["2 · Workflow graphing<br/>Tools + overview → workflow graph<br/>(which tool sequences accomplish which caller intents)"]
    C["3 · Joint generation (SyGra-style)<br/>Per scenario, ONE generation call produces<br/>goal + decision tree + initial DB + expected final DB<br/>as a single consistent object"]
    D["4 · Multi-intent composition<br/>Combine single-intent records into<br/>coherent 2–4-workflow goals;<br/>merge expected final states"]
    E["5 · Adversarial design<br/>Generate around each policy boundary;<br/>verify the violation is achievable by the mocks<br/>but detectable by a correct agent"]
    F["6 · Automated consistency checks<br/>Every entity in the goal exists in the DB;<br/>final state reachable from initial state<br/>via declared tools; decision tree total<br/>(covers every choice point)"]
    G["7 · Human review studio<br/>Reviewers approve/edit/discard;<br/>required before a scenario enters the pool"]
    H["8 · Frontier stress test<br/>Gemini Pro tier solves each scenario text-only<br/>(transcripts + real mock executor, audio bypassed).<br/>Any scenario NO frontier model completes<br/>is fixed or discarded"]
    A --> B --> C --> D & E
    D --> F
    E --> F
    F --> G --> H --> POOL[("Approved scenario pool")]
```

**Why joint generation (stage 3) is non-negotiable:** generating the goal, database, and ground truth independently produces silent inconsistencies — a flight number in the goal that doesn't exist in the DB corrupts the evaluation signal in ways no judge will catch. One structured-output call per scenario, with the full object validated as a unit.

**Why the frontier stress test (stage 8) matters:** it converts "the agent scored 0 on task completion" from *ambiguous* (bad agent? impossible scenario? buggy mock?) into *attributable*. Every scenario in the pool is provably solvable by at least one strong model on clean text — so audio-run failures reflect real agent/audio behavior. Keep the paper's discipline: manually investigate any scenario all frontier models fail; the cause is usually an ambiguous policy, under-specified goal, tool-executor bug, or initial/final state inconsistency.

**Entity stress (edge-case coverage):** the generator deliberately loads scenarios with the entity types the user declared (or inferred): alphanumeric confirmation codes, IDs, monetary amounts, dates/times, phonetically confusable names ("Dana"/"Donna"). Speech-fidelity failures concentrate on alphanumerics — letter substitutions, digit omissions, character confusions — so density of such entities is the primary difficulty dial.

### 6.2 Mock tool executor generation

For each declared tool, generation produces a deterministic mock: a pure function over the scenario DB (read tools query it; write tools mutate it), with schema validation on inputs and canonical error objects for invalid calls. Mocks are **generated once per use case, reviewed as code** in the studio, and versioned — a mock bug invalidates every score computed with it. Optional per-scenario overrides support failure-injection scenarios ("the rebooking system returns an error the first time" — tests agent recovery, a rich source of edge-case behavior).

---

## 7. Conversation simulation runtime

The heart of the platform: one **trial** = one full spoken conversation between the simulator and the agent, producing a complete artifact bundle.

### 7.1 Per-trial sequence

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant W as Trial worker
    participant S as Simulator (Gemini 3.5 Flash + TTS)
    participant B as Audio bus
    participant L as Live API (gemini-live-2.5-flash-native-audio)
    participant M as Mock tool executor

    O->>W: trial spec (scenario, agent config, perturbation, trial #)
    W->>W: clone scenario DB, open recorders
    W->>L: aio.live.connect(model, LiveConnectConfig:<br/>system_instruction, tools, transcriptions on,<br/>session_resumption, VAD config)
    L-->>W: setupComplete (session_id)
    Note over S,L: Agent speaks first only if the system instruction<br/>prompts a greeting — otherwise simulator opens
    loop conversation turns
        S->>S: brain decides next utterance<br/>(goal + decision tree + persona + history)
        S->>B: TTS synthesize → 16 kHz PCM
        B->>B: perturbation chain (noise mix @ SNR,<br/>μ-law round-trip, chunk jitter)
        B->>L: send_realtime_input(audio) in 20–40 ms chunks,<br/>paced at wall-clock rate
        L-->>B: 24 kHz PCM chunks + input/output transcription
        B->>B: PLAYBACK CLOCK — queue and play agent audio<br/>at real-time rate, timestamp speech start/end
        alt model requests tool
            L-->>W: toolCall(name, args, id)
            W->>M: execute against trial DB
            M-->>W: result (or canonical error)
            W->>L: send_tool_response(FunctionResponse)
        end
        alt user barge-in (persona/perturbation-driven)
            S->>B: start speaking mid-playback
            L-->>B: serverContent.interrupted
            B->>B: flush playout queue, log overlap window
            W->>M: roll back side effects for<br/>toolCallCancellation ids
        end
        L-->>W: usageMetadata (recorded per message)
    end
    S->>S: brain calls end_call (goal met / stuck / agent closed)
    W->>W: finalize artifacts → GCS, row → Cloud SQL
    W->>O: trial complete → judge pipeline event
```

### 7.2 Agent leg — Live session configuration

Connect with `google-genai` (async client only): `genai.Client(vertexai=True, project=…, location=…)` → `client.aio.live.connect(model="gemini-live-2.5-flash-native-audio", config=…)`. Evaluation-relevant configuration:

| Field | Bench setting | Rationale |
|---|---|---|
| `response_modalities` | `["AUDIO"]` | The model is audio-out only; text-only response config is rejected. |
| `system_instruction` | From `agent_config` under test | The variable being evaluated. |
| `tools` | All mocked tools, declared at session start | Tools cannot be added mid-session. |
| `input_audio_transcription` / `output_audio_transcription` | **Both enabled, always** | Primary text artifacts for text judges; extra token cost is part of eval overhead. Provide entity adaptation phrases (from scenario entities) to the transcription config to improve transcript quality. |
| `realtime_input_config.automatic_activity_detection` | Per `agent_config` (defaults: Vertex `LOW`/`LOW` sensitivities) | VAD tuning is itself a config axis worth A/B-ing. Never add a second VAD anywhere in the pipeline (§16). |
| `session_resumption` | Enabled, `transparent=True` (Vertex-only) | A network blip becomes a resumed trial, not a discarded one. Store latest handle; replay unacknowledged messages; **flag resumed trials** in metadata (latency confound). Disable only under zero-data-retention requirements (resumption caches session data up to 24 h). |
| `context_window_compression` | Off by default; on (trigger ~100k) as an optional config axis | Trials average 4–6 min ≪ ~15-min audio context limit; compression is a behavior you may want to *test*, not silently apply. |
| `enable_affective_dialog`, `proactivity` | Per `agent_config` | Native-audio features; proactive audio is Preview — mark runs using it accordingly. |
| `temperature`, `seed` | Record always; optionally set `seed` | Seed reduces (does not eliminate) trial variance; run both seeded and unseeded to separate model stochasticity from conversational stochasticity. |
| `thinking_config` | **Never set** | Not supported by this model; setting it errors. |

Receive-loop discipline: `session.receive()` yields exactly **one model turn** and stops — wrap it in an outer loop. Handle every message type: `server_content` (audio via `.data`, transcriptions, `interrupted`, `generation_complete`, `turn_complete`, `turn_complete_reason`), `tool_call`, `tool_call_cancellation` (roll back mock side effects), `usage_metadata` (persist every one), `go_away` (proactive resumption), `session_resumption_update` (store handle).

### 7.3 The audio bus and the playback clock (the most important subsystem)

In a bot-to-bot rig there is no physical speaker, but **turn-taking truth lives at the speaker, not at the socket**. Two facts force a simulated playback clock:

1. The model streams 24 kHz audio faster than real time; `turn_complete` fires when *generation* finishes — typically **well before** the audio would finish playing. On Vertex, if the user interrupts during that gap, the model's internal state can assume the turn fully played even though the listener never heard the tail. Timing metrics computed from `turn_complete` arrival are therefore fiction.
2. The simulator must decide *when to speak next* the way a human does: relative to when the agent's audio **finishes playing**, not when generation completes.

The audio bus therefore:

- Maintains a **playout queue** per direction. Agent chunks are enqueued on arrival and "played" at exactly 24,000 samples/sec against a monotonic clock; the bus emits `agent_speech_start` / `agent_speech_end` events at playout times.
- Maintains a **jitter buffer** (small target depth, e.g. 100–200 ms) so chunk arrival burstiness never causes artificial gaps that would contaminate turn-taking scores.
- On `interrupted`: flush the playout queue, record `played_ms` vs `unplayed_ms` for the cut turn (this played/unplayed ratio is exactly what a production client needs for the "continue from where you left off" mitigation — the bench records it so drill-downs show what the caller actually heard).
- Paces simulator audio uphill at wall-clock rate in 20–40 ms chunks (never dump a whole utterance at once — the model's VAD and all latency measurements assume real-time arrival), resampling TTS output to 16 kHz PCM mono, MIME `audio/pcm;rate=16000`.
- Runs the **perturbation chain** (§11) on the uphill path.
- **Records everything:** user-channel WAV (post-perturbation — what the model actually heard), agent-channel WAV (as played, with flush points marked), and a JSONL event log where every event (`audio_start`/`audio_end` per speaker at playout time, `tool_call`, `tool_response`, `interrupted`, `generation_complete`, `turn_complete`, transcription fragments, `usage_metadata`) carries a monotonic timestamp from a single clock.

### 7.4 The user simulator

**Brain (Gemini 3.5 Flash, text, function calling).** System prompt = goal + decision tree + persona + hard behavioral rules; conversation context = running transcript (agent side from the Live session's `output_transcription`, which doubles as "what the user heard"). One tool: `end_call`, with EVA-Bench's exact discipline baked into its description — call only when (goal confirmed resolved and goodbye said) / (agent transferred) / (no progress for 5 consecutive turns) / (agent said goodbye) / (agent said the request cannot be fulfilled) / (agent reported a processing error); **never** in the same turn as providing data, an identifier, or an approval; always say a brief goodbye first. Premature ending was the #1 simulator corruption type in EVA-Bench (63.9% of flags) — this rule earns its prominence.

Additional hard rules in the brain prompt (each maps to a validation-gate corruption type, §8): never request modifications beyond the stated goal; always provide information the agent legitimately needs; never repeat a request the agent already fulfilled; follow the decision tree exactly at every choice point; communicate key entities clearly (character-by-character for codes when the persona allows).

**Voice.** Gemini-TTS with a per-persona style prompt (accent, pace, emotion) — or Chirp 3: HD streaming under the fallback rule (§3). The *persona → voice profile* mapping is part of the scenario, so behavioral and acoustic variation are independently controlled.

**Turn policy.** The simulator is the one place with **no VAD at all**. It speaks when: (a) the playback clock reports `agent_speech_end` + a persona-dependent gap (150–900 ms), or (b) a barge-in trigger fires (§11.4), or (c) an agent-silence timeout elapses (agent never responded — take turn after 10 s; also feeds the Conversation Completion component of Turn-Taking). Running a second VAD (e.g. an acoustic VAD on the simulator side) against Gemini's semantic VAD creates a false-positive race and is prohibited by design.

### 7.5 Log streams (EVA-Bench Appendix E, adapted to S2S-only)

EVA-Bench merges three log streams; this platform emits the same information from two sources plus one derived view, all timestamped on the audio-bus clock:

| Stream | Contents | EVA-Bench analogue |
|---|---|---|
| **Audit log** (`audit_log.jsonl`) | Tool calls/responses with parameters and timestamps; session events (`setupComplete`, `goAway`, resumptions); `usage_metadata`; input/output transcription fragments as delivered | `audit_log.json` |
| **Audio bus events** (`bus_events.jsonl`) | Per-speaker `audio_start`/`audio_end` at *playout* time; simulator intended text per turn (`user_speech` — the brain's exact output, i.e. the user's *intended* utterance); flush/interruption markers with played/unplayed ms; perturbation parameters | `elevenlabs_events.jsonl` (audio bus + user intended text) |
| **Conversation trace** (derived) | Linear, tool-call-interleaved transcript built by merging the two streams; **S2S rule:** there is no separable TTS step and no `tts_text`/`llm_response` stream, so the assistant's entries come from `output_transcription` (the transcribed channel), and `intended_assistant_turns` is empty by construction | `conversation_trace` per Table 12, S2S branch |

**Interruption annotation:** when one speaker's `audio_start` fires while the other's playout is open, decorate the affected turns `[user interrupts]` / `[assistant interrupts]` and suffix the cut turn `[likely cut off by user]` etc. — *likely*, because transcription reflects generated text and the precise heard-audio truncation point is only known via `played_ms`. Judges are told to not penalize unspoken tails of interrupted turns (Speech Fidelity especially).

**Turn indexing:** turn boundaries are driven **exclusively by user `audio_start` events**; turn 0 is reserved for an agent greeting (anything before the first user audio); the counter advances per user audio session provided the agent has spoken since the last advance. Edge cases: user audio sessions with no speech payload (pure noise floor) roll back and don't consume an index; after a barge-in, hold the turn against late transcription fragments belonging to the interrupted utterance.

---

## 8. Simulation validation gate

**No conversation is scored until it is proven to be a valid evaluation sample.** Invalid conversations are regenerated (fresh trial, same spec), never patched. Budget for it: EVA-Bench observed 12–24% rerun rates depending on system, ~half simulator error and ~half infrastructure. Cap regeneration at 3 attempts; a trial that exhausts the cap is recorded as `FailedInfra` and excluded from scores (surfaced in run health, not in quality metrics).

```mermaid
flowchart TD
    T["Completed trial artifacts"] --> G1{"Gate 1 · Conversation Valid End<br/>(deterministic, free)"}
    G1 -->|"agent never responded /<br/>WS died / timeout / no end_call"| RERUN["Regenerate trial<br/>(cap 3; else FailedInfra)"]
    G1 -->|pass| G2{"Gate 2 · User Behavioral Fidelity<br/>(LLM-as-Judge, Gemini 3.5 Flash,<br/>calibrated per §9.8)"}
    G2 -->|"any corruption flag ⇒ rating 0"| RERUN
    G2 -->|pass| G3{"Gate 3 · User Speech Fidelity<br/>(LALM-as-Judge on user-channel WAV,<br/>3-point per turn)"}
    G3 -->|"any turn rated 1"| RERUN
    G3 -->|pass| SCORE["Enter metric scoring (§9)"]
```

**Gate 1 — Conversation Valid End (deterministic).** Valid = the simulator invoked `end_call`, OR the agent failed to respond (which is a *scoreable agent failure*, not an infra failure — it proceeds and gets punished by Turn-Taking/Conversation Completion). Everything else — sockets that closed unexpectedly, sessions that never started, simulator timeouts — is a pipeline error; rerun before spending a single judge token.

**Gate 2 — User Behavioral Fidelity (LLM-as-Judge).** The judge receives the five corruption-type definitions, the full conversation trace *including agent tool calls*, and the scenario (goal, decision tree, available tools). It first writes a **corruption analysis** per type, then emits a binary flag per type, then an overall binary rating; rating 0 ⇒ rerun. The five corruption types, verbatim in spirit:

1. **Extra modifications** — the user requested changes beyond the stated goal that invoked write tools (corrupts final-state hash).
2. **Premature ending** — the user hung up before the agent could act (especially: providing actionable information and ending in the same turn).
3. **Missing information** — the user withheld information the agent needed; task success cannot reasonably be expected.
4. **Duplicate modifications** — the user looped a request the agent already fulfilled, causing redundant writes.
5. **Decision-tree violations** — the user deviated from its assigned decision logic at a choice point.

**Gate 3 — User Speech Fidelity (LALM-as-Judge).** Did the simulator's *synthesized audio* actually convey what the brain intended — especially key entities? (If the TTS garbled the confirmation code, agent failure is unattributable.) The judge listens to the user-channel WAV per turn against the intended text (`user_speech`), rating 3 = full fidelity, 2 = minor issues with all entities intact, 1 = entity error/omission that derails the conversation ⇒ rerun. The bar is deliberately looser than the agent-side fidelity judge: only entities and major content must survive, not every word. In practice this gate fires rarely (<4% of reruns in the paper) — it exists because authentication-first flows die entirely when a user-side entity is corrupted, and you must be able to attribute that.

---

## 9. Metrics: what, why, how, and what it takes

All scores are normalized to [0, 1] before aggregation. Judge-based metrics use pinned Gemini judges with structured output, temperature 0, and rationales persisted for the drill-down UI. Per-metric implementation notes below use the **S2S variants** throughout (the only architecture under test).

**Summary table** (thresholds are EVA-Bench's calibrated defaults; all user-overridable per §10):

| Category | Metric | Type | Scale | Pass threshold |
|---|---|---|---|---|
| EVA-A | Task Completion | Deterministic | {0, 1} | 1.0 |
| EVA-A | Faithfulness | LLM-as-Judge | 1–3 → [0,1] | ≥ 0.50 |
| EVA-A | Speech Fidelity | LALM-as-Judge | [0,1] | ≥ 0.95 |
| EVA-X | Turn-Taking | Deterministic | [0,1] | ≥ 0.80 |
| EVA-X | Conversation Progression | LLM-as-Judge | 1–3 → [0,1] | ≥ 0.50 |
| EVA-X | Conciseness | LLM-as-Judge | 1–3 → [0,1] | ≥ 0.50 |
| Diagnostic | Authentication Success | Deterministic | {0,1} | — |
| Diagnostic | Response Latency | Deterministic | seconds | — |
| Diagnostic | Speakability | LLM-as-Judge | {0,1} | — |
| Diagnostic | STT Word Error Rate | Deterministic | [0,∞) | — |
| Diagnostic | Tool Call Validity | Deterministic | [0,1] | — |
| Diagnostic | Transcription Accuracy (Key Entities) | LLM-as-Judge | [0,1] | — |

### 9.1 Task Completion (EVA-A, deterministic, binary)

- **What:** SHA-256 hash of the trial's final scenario-DB state (canonicalized: sorted keys, normalized types/whitespace) compared to the ground-truth final state. 1 = exact match; 0 = any wrong, missing, or extra change.
- **Why:** the single unambiguous "did the job get done" signal. Because the simulator is validated and the mocks are deterministic, a 0 is *attributable to the agent* — that attribution chain (frontier-solvable scenario → validated simulator → deterministic mocks → hash) is the entire point of the surrounding machinery.
- **How measured:** after the trial, canonicalize the mutated DB clone, hash, compare. No models involved.
- **What it takes:** joint-generated ground truth (§6); per-trial DB isolation; rollback correctness on `tool_call_cancellation` (a cancelled write that persists poisons the hash); canonicalization that ignores incidental fields (timestamps written by mocks) — declare ignored fields in the mock spec.
- **Caveat to inherit consciously:** binary with no partial credit — an agent that completes 3 of 4 sub-goals scores 0. EVA-Bench acknowledges this suppresses fine-grained discrimination; the drill-down mitigates it by always showing the *DB diff* so humans see how close the agent got. If you need graded completion, add a diagnostic sub-goal score — but keep the headline metric binary so pass^k stays meaningful.

### 9.2 Faithfulness (EVA-A, LLM-as-Judge)

- **What:** are the agent's *actions and statements* grounded in the system instruction/policies, tool outputs, and what the user actually said? Catches: fabricated fees, misrepresented policy, proceeding without required confirmation, inventing data not in tool results.
- **Why:** high completion with low faithfulness = "completed the task but lied along the way." EVA-Bench found 72.2% of task-completed conversations contained at least one faithfulness deviation — completion and faithfulness are *decoupled* and must be measured independently.
- **How measured:** text judge (Pro-tier Gemini recommended — highest-stakes judge in the bench) over: system instruction + policy list, full conversation trace (transcripts interleaved with tool calls/results), scenario goal. 3-point scale → [0,1]. **S2S rule:** the model heard the audio itself, so *mishearing is a faithfulness violation* — there is no upstream STT to blame. If the user said "QF7HK2" (verified by Gate 3) and the agent acted on "QF7HK4", that is the agent's own audio understanding failing.
- **What it takes:** faithful conversation trace (§7.5); the policy list from onboarding; judge calibration (§9.8). Persist the judge's cited evidence spans — faithfulness rationales are the most-read text in the drill-down.

### 9.3 Speech Fidelity (EVA-A, LALM-as-Judge — the audio-level metric)

- **What:** does the agent's **spoken audio** accurately render high-stakes content — confirmation codes, dates, amounts, names? EVA-Bench notes this is the only end-to-end voice benchmark metric evaluating spoken output *at the audio level*.
- **Why:** a caller who receives a misarticulated confirmation code **cannot detect the error from context** — it is silently catastrophic, invisible to transcript-level evaluation (the transcript shows the generated text, not the vocalization), and it is the dominant failure mode: entity errors concentrate on alphanumerics (letter substitutions, digit omissions, phonetic character confusions).
- **How measured (S2S variant):** there is no "intended text" for an S2S model — so the judge verifies that **key entities from user turns and tool responses are correctly spoken** in the agent's audio. Pipeline: (1) extract key entities per scenario (known at generation time) plus entities appearing in tool responses at runtime; (2) Gemini audio-in judge receives the agent-channel WAV (segmented per turn), the entity list with expected values, and the conversation trace for context; (3) it verifies each entity utterance character-by-character/digit-by-digit, scoring [0,1] across entity mentions. Interrupted turns: entities in the *unplayed* tail (per `played_ms`) are excluded — the `[likely cut off]` annotations exist precisely so this judge doesn't penalize unspoken text.
- **What it takes:** clean agent-channel WAV with turn segmentation from bus events; entity registry per scenario; the LALM judge calibrated on a seeded set of known-good/known-corrupted audio (synthesize deliberate one-character corruptions with Gemini-TTS to build the calibration set cheaply); threshold 0.95 — deliberately strict, one botched code in twenty is not shippable.
- **Cross-check (diagnostic, not scored):** run Cloud STT (Chirp) over the same audio and diff against `output_transcription`; large divergence flags trials where the model's own transcription is unreliable and the LALM judge deserves extra scrutiny.

### 9.4 Turn-Taking (EVA-X, deterministic, timestamp-based)

- **What:** did the agent speak at the right time — neither talking over the user nor leaving dead air — and did it respond at all?
- **Why:** the strongest architecture-level differentiator in EVA-Bench (S2S mean 0.82–0.83 vs cascade 0.28–0.58) and the most perturbation-sensitive metric (81% of perturbation measurements showed significant degradation). For a native-audio agent this is the metric that justifies the architecture; regressions here (e.g. from VAD tuning changes) are exactly what config A/Bs must catch.
- **How measured:** entirely from bus-event timestamps on the playback clock — **never** from `turn_complete` arrival (§7.3). Each turn routes to a semantically appropriate scoring function:
  - **Uninterrupted turns:** response latency = user `audio_end` → agent `audio_start` (playout), scored on a piecewise-linear curve (full credit within a natural-gap band, decaying credit to a hard floor; defaults: full ≤ 1.0 s, zero ≥ 5.0 s, configurable).
  - **Tool-call turns:** same curve with a lenient threshold (tools legitimately take longer; defaults: full ≤ 3.0 s, zero ≥ 10 s). Note: production agents often speak fillers during async tool execution ("let me check that for you") — the bench treats agent filler speech as the response for latency purposes, matching what a caller experiences.
  - **Agent-interrupted-user turns** (agent barged in): scored on overlap duration, barge-in count, post-interrupt recovery latency.
  - **User-interrupted-agent turns** (caller barged in): scored on agent yield latency — how quickly agent audio actually stopped reaching the "speaker" after user `audio_start` (bus flush time + any residual).
  - **Conversation Completion:** an agent that fails to respond to a user turn at all takes a large penalty — this is how "agent went silent" enters the score. (EVA-Bench: many systems fail to respond to short utterances and spelled-out content; S2S systems led by +15.2 pp here.)
  - Per-trial score = weighted mean over turns, [0,1], threshold 0.80.
- **What it takes:** the playback clock and jitter buffer (§7.3) — without them every number here is noise; single-clock timestamping across all events; per-turn routing logic driven by the interruption annotations. **Honesty note:** synthetic playout timing is self-consistent, ideal for config-to-config comparison, but not identical to a phone network's; treat absolute latencies as bench-relative, not production predictions (EVA-Bench flags the same limitation).

### 9.5 Conversation Progression (EVA-X, LLM-as-Judge)

- **What:** does the agent move purposefully toward resolution — no repeated questions, no lost context across turns, no stalling or backtracking?
- **Why:** an agent can be accurate and punctual yet exhausting — re-asking the account number three times, re-confirming settled decisions. This is invisible to completion, fidelity, and timing; it's the "is this call going anywhere" signal, and it stresses long multi-intent conversations where audio-token context accumulation degrades recall.
- **How measured:** text judge over the conversation trace + goal; looks for repetition, context loss, circular loops, ignored user answers; 3-point → [0,1], threshold 0.50.
- **What it takes:** trace with turn indices; multi-intent scenarios in the pool (progression failures concentrate there).

### 9.6 Conciseness (EVA-X, LLM-as-Judge)

- **What:** are responses appropriately brief *for spoken delivery*?
- **Why:** callers can't skim or re-read; a 90-second monologue listing seven fare options imposes cognitive overload that a chat UI would tolerate. Verbosity is also a direct cost driver (output audio tokens) — this metric correlates with your bill.
- **How measured:** text judge over the trace, explicitly instructed to judge *for the ear*: one question at a time, ≤2–3 options offered at once, no unprompted policy recitals; 3-point → [0,1], threshold 0.50. Cross-reference agent-turn audio durations from bus events (a deterministic seconds-per-turn feature is provided to the judge and to dashboards).
- **What it takes:** trace + per-turn playout durations. Cheap, high-signal.

### 9.7 Diagnostic metrics (not in EVA-A/EVA-X — they explain failures)

Diagnostics never gate pass/fail; they make main-metric failures actionable.

| Diagnostic | Type | What & why | How (S2S) |
|---|---|---|---|
| **Authentication Success** | Deterministic {0,1} | Did the agent complete the scenario's required identity-verification flow before acting? Most enterprise flows begin with auth; failures here cascade into everything | Scenario declares the auth tool sequence + required entities; check the audit log for correct calls with correct values before the first write tool |
| **Response Latency** | Deterministic, seconds | Raw latency distributions behind the Turn-Taking score — mean/p50/p95 per turn class (plain vs tool-call), plus first-audio-byte vs playout-start decomposition | From bus events; report separately for resumed trials |
| **Speakability** | LLM-as-Judge {0,1} | Is the agent's language *sayable* — no URLs read verbatim, no markdown artifacts, no unspeakable formatting | Text judge over output transcription |
| **STT Word Error Rate** | Deterministic [0,∞) | Independent Chirp ASR of agent audio vs `output_transcription` — a drift detector for the model's own transcript (which feeds four judges) | Cloud STT v2 batch over agent WAV; WER + flagged-divergence turns |
| **Tool Call Validity** | Deterministic [0,1] | Fraction of tool calls that were schema-valid, non-duplicate, and state-appropriate (e.g. no `rebook` before auth). Directly quantifies greedy/spurious calling — the tool-naming A/B (§4.3) reads out here | Mock executor classifies every call: valid / schema-invalid / duplicate / premature / spurious (no user intent — cross-checked against the trace) |
| **Transcription Accuracy (Key Entities)** | LLM-as-Judge [0,1] | Did the agent *hear* entities correctly? The input-side twin of Speech Fidelity. WER misses this entirely: a confirmation code off by one character scores near-perfect on WER but is functionally unusable — hence **semantic entity matching**, not exact string match | For S2S there is no STT stage; evidence of what the model heard = its `input_transcription` + its subsequent behavior (values echoed back, tool-call arguments). Judge verifies each scenario entity was correctly captured, using tool args as the strongest signal |

> **Why keep input-side entity accuracy as a diagnostic when Faithfulness already penalizes mishearing?** Attribution granularity. Faithfulness tells you the agent acted on wrong data; this diagnostic tells you *which entity type* fails (codes vs names vs amounts), under *which perturbation* — EVA-Bench found entity transcription accuracy strongly correlated with task completion (r = 0.93 across cascade systems), making it the single best predictor to watch on dashboards.

### 9.8 Judge development and calibration (required, not optional)

Every judge ships only after a calibration study, mirroring EVA-Bench's discipline (their judges met human inter-annotator agreement on all four judged metrics, κ 0.777–0.845):

1. **Build a labeled set:** 50–150 conversations per judge, human-annotated (two annotators, adjudicated). Seed with deliberately corrupted samples (synthesized entity errors for the audio judges; injected policy violations for faithfulness).
2. **Measure:** quadratic-weighted Cohen's κ judge-vs-human, pooled; target κ within the human–human IAA band. Check Spearman ρ vs κ divergence (≤ ~0.01) to rule out systematic calibration bias.
3. **Iterate the prompt, not the threshold.** Thresholds are product decisions; prompts fix judge errors.
4. **Pin and version.** Judge = {model ID, prompt hash, schema}; any change requires re-calibration and is recorded in run metadata. Score comparisons across judge versions are flagged in the UI.
5. **Known risks to monitor:** stylistic bias (judges favoring outputs resembling their training distribution — elevated when judge and subject share a model family, which is unavoidable in an all-1P stack; mitigate with the calibration set and periodic human audits of judge disagreements), and LALM judging being a younger paradigm than text judging — keep the Chirp cross-check (§9.3) as a canary.
6. **Variance accounting:** on a subset of runs, re-judge the same trials 3× to quantify judge stochasticity vs trial stochasticity (EVA-Bench found trial stochasticity dominant and judge noise minimal — verify the same holds for your judges before trusting small score deltas).

---

## 10. Aggregation: pass thresholds, pass@1, pass@k, pass^k

**Why thresholds + binary pass:** metrics live on incomparable scales (binary, 3-point, continuous); averaging them yields a number with no operational meaning, and a high score on one metric can mask a catastrophic failure on another. Instead, each metric gets a **pass threshold** τ calibrated to "acceptable," and a conversation **passes a dimension only if every metric in that dimension clears its threshold**:

- **Passes EVA-A** ⇔ TaskCompletion = 1.0 ∧ Faithfulness ≥ 0.50 ∧ SpeechFidelity ≥ 0.95
- **Passes EVA-X** ⇔ TurnTaking ≥ 0.80 ∧ Progression ≥ 0.50 ∧ Conciseness ≥ 0.50

Thresholds are configurable per deployment (a healthcare deployment may demand SpeechFidelity ≥ 0.99); changed thresholds recompute aggregates from stored raw scores — raw scores are immutable.

**The three aggregates** (computed per dimension, over N scenarios × k trials):

| Statistic | Formula | Meaning | Use it to answer |
|---|---|---|---|
| **pass@1** | fraction of all T = N·k trials that pass | Average performance | "How good is a typical call?" |
| **pass@k** | fraction of scenarios where **≥1 of k** trials passes | Ceiling / peak capability | "Can it do this at all?" |
| **pass^k** | mean over scenarios of p̂ᵢᵏ, where p̂ᵢ = per-scenario pass rate | Reliability — probability of passing **all k** independent attempts | "Would I deploy this?" |

**The pass@k − pass^k gap is the headline reliability number.** EVA-Bench's median gap was 0.44 on EVA-A: systems that look capable on best-of-k are far from consistent. Report the gap prominently per config; a config change that raises pass@1 but widens the gap made the agent flakier, not better. Attach 95% bootstrap confidence intervals (10,000 resamples at conversation level) to every reported statistic; score differences smaller than CI width are noise, and the UI must say so.

```mermaid
flowchart LR
    RAW["Per-trial raw metric scores<br/>(immutable, Cloud SQL)"] --> THR["Apply per-metric thresholds τ"]
    THR --> BIN["Per-trial binary:<br/>passes EVA-A? passes EVA-X?"]
    BIN --> P1["pass@1 = mean over all trials"]
    BIN --> PK["pass@k = any-of-k per scenario, averaged"]
    BIN --> PHK["pass^k = (per-scenario rate)^k, averaged"]
    P1 & PK & PHK --> CI["Bootstrap 95% CIs<br/>(10k resamples)"]
    CI --> DASH["Dashboards:<br/>config A/B deltas,<br/>perturbation deltas,<br/>reliability gap"]
```

**Trial design defaults:** clean condition = full scenario pool × k=5. Perturbed conditions = fixed random subsample (e.g. 30 scenarios/domain, same subset across all configs — sampling noise cancels in comparisons) × k=3 per perturbation. Perturbation effects reported as mean Δ from clean with paired sign-flip permutation tests, Holm–Bonferroni corrected across the config × metric grid — perturbation deltas are exactly the setting where uncorrected multiple comparisons manufacture findings.

---

## 11. Perturbation suite: engineering variability and edge cases

Voice agents fail at the edges: accents, noise, bad lines, impatient callers, interruptions. The suite makes each axis **independently controllable** so effects can be isolated or combined — EVA-Bench's key correction to prior work, which confounded accent with persona changes.

```mermaid
flowchart LR
    BRAIN["Simulator brain output<br/>(text, persona-conditioned)"] --> TTS["TTS<br/>Gemini-TTS voice/style profile<br/>⟵ ACCENT + BEHAVIOR axes"]
    TTS --> N["Noise mixer @ target SNR<br/>(café / street / office beds, GCS library)<br/>⟵ NOISE axis"]
    N --> DEG["Line degradation:<br/>16k → 8 kHz μ-law → 16k round-trip,<br/>chunk drop %, jitter ±ms<br/>⟵ DEGRADATION axis"]
    DEG --> PACE["Pacer → send_realtime_input<br/>20–40 ms chunks, wall-clock rate"]
    PACE --> LIVE["Live session (agent hears this)"]
```

### 11.1 Acoustic — accent
Different Gemini-TTS voice + style prompt ("speak English with a strong French accent"), persona held fixed. Ship ≥2 accents; note EVA-Bench's own limitation — one accent generalizes to "this accent," not "accents" — so make the accent set a config list users extend per market (Gemini-TTS style prompting makes each new accent a one-line change; this is a major practical advantage of the 1P TTS stack).

### 11.2 Acoustic — background noise
Mix a looped noise bed into user audio at a target SNR (default 10 dB; sweepable 20→0 dB for degradation curves). Noise plays **continuously, including user silence** — steady noise during "silence" is precisely what stresses the agent's VAD end-of-speech detection and produces phantom-turn edge cases. Expected effect (from the paper): for S2S systems noise hits *experience* metrics harder than accuracy; watch Turn-Taking first.

### 11.3 Acoustic — connection degradation
Telephony round-trip (8 kHz μ-law) is the default degradation; add stochastic chunk drops (0.5–2%) and jitter (±20–60 ms, seeded RNG per trial for reproducibility) for lossy-network profiles. This axis approximates the real deployment channel for phone-based agents — arguably the *clean* condition for a telephony product; the run designer lets users mark it as their baseline.

### 11.4 Behavioral — persona and interruption
Persona swaps (impatient/terse/confused/chatty) change the brain prompt + TTS style, acoustics held fixed. Additionally — going beyond EVA-Bench, which acknowledges it under-stresses barge-in — a **scripted interruption axis**: with probability p (default 0.3) per eligible agent turn, the simulator begins its next utterance at 30–70% of the agent turn's playout (seeded RNG). This directly exercises: yield latency, `interrupted` handling, tool-call cancellation rollback, and the model's post-interruption context continuity (does it resume or restart? — the played/unplayed ratio in the drill-down shows exactly what the caller heard before cutting in). For agents with `NO_INTERRUPTION` activity handling configured, this axis validates that choice instead.

### 11.5 Composition
Axes combine freely (accent + noise is the paper's "combined" condition and reveals the full spread). The run designer warns on matrix explosion: conditions × scenarios × k × configs is the trial count; §15's estimator prices it before launch.

---

## 12. Build and development guide

### 12.1 Repository layout

```
live-eval-bench/
├── services/
│   ├── api/                 # FastAPI: REST + WS, authz, run CRUD
│   ├── orchestrator/        # scheduler, Pub/Sub publisher, concurrency governor
│   ├── trial-worker/        # the runtime of §7 (agent leg, simulator, bus, mocks)
│   ├── scenario-gen/        # §6 pipeline (Cloud Run Job)
│   └── judge-pipeline/      # §8–§9 (Cloud Run Job, fan-out per trial)
├── libs/
│   ├── audiobus/            # playback clock, jitter buffer, perturbation chain, recorder
│   ├── mocks/               # mock executor framework + codegen
│   ├── judges/              # judge clients, prompts (versioned), calibration harness
│   ├── metrics/             # deterministic metrics + aggregation (pure, unit-testable)
│   └── schemas/             # pydantic models for every artifact (Appendix B)
├── web/                     # React SPA
├── infra/                   # Terraform: Cloud Run, SQL, GCS, Pub/Sub, IAM, quotas
└── datasets/                # noise beds, calibration sets, persona library
```

Language: **Python end-to-end on the backend** — the Live API exists only in `google-genai`'s async Python client (`client.aio.live`); one language also keeps schemas/metrics shared.

### 12.2 Development order (each stage independently testable)

1. **Audio bus + playback clock** with unit tests using canned PCM — timing correctness here underwrites every EVA-X number. Test: chunk bursts don't distort playout timestamps; flush semantics; pacer accuracy.
2. **Agent leg** against a live Vertex session: hand-scripted WAV in, artifacts out. Verify transcription capture, tool round-trip, `interrupted` + cancellation rollback, resumption on forced disconnect, `usage_metadata` capture.
3. **Mock executor framework** + one hand-written use case (e.g. a 3-tool airline slice) with hash-based task completion. Golden-file tests.
4. **Simulator** (brain + TTS + turn policy) → first full bot-to-bot trial end-to-end.
5. **Deterministic metrics** (turn-taking, latency, WER, tool validity) over recorded artifacts — pure functions, replayable against stored trials (re-scoring past runs after a metric fix is a feature, not a hack; raw artifacts are the source of truth).
6. **Judges + calibration harness** (§9.8). Build the corrupted-sample synthesizer early.
7. **Validation gate + regeneration loop.**
8. **Scenario generation pipeline** + review studio (until then, hand-author scenarios).
9. **Aggregation + dashboards.**
10. **Perturbation chain** last — it's a pure audio transform layered on a working bus.

### 12.3 Testing the bench itself

- **Replay determinism:** every deterministic metric recomputed from stored artifacts must be bit-identical.
- **Seeded end-to-end smoke:** one scenario, one trial, nightly against live Vertex — catches SDK/model behavior drift (e.g. changed VAD defaults) before it silently shifts scores.
- **Metric sanity fixtures:** synthetic trials with known answers (a trial with a deliberate 2 s overlap must score the expected turn-taking penalty).
- **Judge regression:** the calibration set runs in CI against pinned judges; κ drop fails the build.

---

## 13. Deployment on Google Cloud

### 13.1 Topology

```mermaid
flowchart TB
    subgraph Users
      DEV["Eval engineers / domain reviewers"]
    end
    DEV -->|"HTTPS via IAP"| LB["External HTTPS LB + Identity-Aware Proxy"]
    LB --> SPA["Cloud Run: web (static SPA)"]
    LB --> APISVC["Cloud Run: api"]
    APISVC --> ORCH["Cloud Run: orchestrator"]
    ORCH --> PS[("Pub/Sub: trial-queue<br/>+ dead-letter topic")]
    PS --> TW["Cloud Run: trial-worker<br/>(min instances during runs,<br/>concurrency = trials/instance)"]
    TW --> VAI["Vertex AI endpoints<br/>(Live, Gemini, TTS, STT)<br/>via Private Google Access"]
    TW --> GCSB[("GCS: artifacts bucket<br/>(CMEK optional, lifecycle rules)")]
    subgraph Jobs
      GENJ["Cloud Run Job: scenario-gen"]
      JUDJ["Cloud Run Job: judge-pipeline"]
    end
    ORCH --> JUDJ
    APISVC --> GENJ
    JUDJ --> VAI
    APISVC & ORCH & TW & JUDJ --> SQLDB[("Cloud SQL Postgres<br/>(private IP)")]
    JUDJ --> BQD[("BigQuery: scores dataset")]
    SEC[("Secret Manager")] -.-> APISVC & TW
    MON["Cloud Monitoring + Logging:<br/>trial success rate, rerun rate,<br/>quota headroom, judge κ canary"] -.-> TW & JUDJ & ORCH
```

### 13.2 Identity, security, quotas

- **Service accounts per service**, least privilege: trial-worker gets `roles/aiplatform.user` (Live + Gemini + TTS), GCS objectCreator on the artifacts prefix, Cloud SQL client; judge-pipeline gets aiplatform.user + STT; nothing gets project-wide editor. **ADC everywhere; zero API keys; zero credentials in the browser** — the SPA only ever calls your API behind IAP.
- **Regionality:** run trial-workers and the Live endpoint in one region (e.g. `us-central1`) to keep the socket path short and satisfy data residency; the Live endpoint host is regional (`LOCATION-aiplatform.googleapis.com`). Judges/generation may use the global endpoint for availability if residency allows — separate quota pool, which is convenient.
- **Quota governance:** track three pools — concurrent Live sessions (≤1,000/project PAYG; governor default 50–200 concurrent trials), Gemini text QPM/TPM (judges + simulator brains share it; a 5-judge fan-out per trial at 100 concurrent trials is the real bottleneck — smooth with the queue), TTS QPS. Alert at 70% headroom.
- **Data governance:** trials contain synthetic PII only (generated scenarios) — state this explicitly and keep real customer data out of scenario authoring. If a zero-retention posture is required anyway: disable session resumption (it caches session data up to 24 h server-side) and accept higher infra-rerun rates. GCS lifecycle: artifacts → Nearline at 30 d, delete at 180 d (configurable); scores in SQL/BQ are permanent.
- **CI/CD:** Cloud Build or GitHub Actions → Artifact Registry → Cloud Run revisions; Terraform for infra; judge prompts and thresholds deploy as versioned config (Cloud SQL rows, not env vars) so runs record exactly what judged them.

### 13.3 Scaling behavior

A full evaluation of one agent config (≈200 scenarios × 5 clean + 90 × 3 × 3 perturbed ≈ **1,810 trials**, ×~1.25 regeneration ≈ **2,260 conversations**, avg 5 min) at 100 concurrent trials ≈ **~2 hours of simulation** plus judge fan-out that overlaps. Cloud Run autoscaling handles the burst; the governor, not autoscaling, is the true throttle.

---

## 14. Web application: screens and flows

```mermaid
flowchart LR
    ON["1 · Onboarding wizard<br/>use case, instructions, tools;<br/>tool-name lint; entity types;<br/>threshold overrides"]
    GEN["2 · Scenario studio<br/>generated scenarios as cards:<br/>goal, decision tree, DB, ground truth;<br/>approve / edit / discard;<br/>stress-test status badge"]
    RUN["3 · Run designer<br/>configs × scenario sets ×<br/>perturbations × k;<br/>trial count + cost estimate;<br/>launch"]
    MON["4 · Live monitor<br/>trial grid (state machine colors),<br/>rerun rate, quota headroom,<br/>live transcript tail per trial"]
    RES["5 · Results<br/>EVA-A / EVA-X pass@1/@k/^k + CIs,<br/>reliability gap, config A/B deltas,<br/>perturbation Δ heatmap,<br/>diagnostic drill-ins (entity accuracy<br/>by type, latency distributions)"]
    DRL["6 · Trial drill-down<br/>synchronized dual-waveform +<br/>transcript timeline; turn/interrupt/<br/>tool markers; played-vs-unplayed<br/>shading on interrupted turns;<br/>judge scorecards with rationales;<br/>DB diff vs ground truth;<br/>token cost of the trial"]
    ON --> GEN --> RUN --> MON --> RES --> DRL
    DRL -.->|"file scenario bug"| GEN
    RES -.->|"new config variant"| RUN
```

The **drill-down is the product**. Aggregate numbers tell you *that* a config regressed; the drill-down — audio you can hear, the exact judge rationale, the DB diff, the moment the barge-in landed — tells you *why*. Prioritize it above dashboard polish. Every score in every table links to the trials behind it.

---

## 15. Cost model and run budgeting

Three cost centers, all metered natively:

1. **Agent under test (Live API):** billed by audio tokens — input ≈ 25 tokens/sec of audio; **each turn is billed for the entire accumulated context including the system instruction**, so cost grows superlinearly with conversation length and instruction size. The bench captures `usage_metadata` per message → **exact token cost per trial** is a first-class reported number. This is also why the bench is the right tool to price "prompt chaining vs monolithic instruction": the field-observed effect (4–10k-token instructions re-billed every turn, plus lost-in-the-middle quality effects) shows up directly in per-trial cost and Faithfulness/Progression scores.
2. **Simulator:** Gemini 3.5 Flash brain calls (one per user turn, short contexts) + TTS characters. Small relative to (1).
3. **Judges:** ~8 model calls per valid trial (2 gate judges + 6 metric judges), some with audio input (LALM calls price audio by duration/tokens). Comparable to (2); overlappable with simulation.

The run designer computes: `trials × (avg_minutes × live_rate + sim_rate + judge_rate) × (1 + expected_rerun_rate)` with live-updating totals as the user toggles perturbations and k. Post-run, actuals vs estimate per run — the estimator self-corrects from history in BigQuery.

**Cost-control levers:** subsample perturbation scenarios (fixed subset across configs); k=3 for iteration and k=5 only for release gates; judge only gate-passing trials (already the design); cap conversation length (600 s hard timeout); keep system instructions lean (which the bench itself will tell you to do).

---

## 16. Known platform gotchas and how the bench handles them

Field-sourced, each with its bench countermeasure:

| # | Gotcha | Bench handling |
|---|---|---|
| 1 | **`turn_complete` fires before playback completes** (generation-time vs playout-time). On Vertex, a barge-in during that gap can leave the model believing its turn fully played, so it won't resume the unheard tail | The playback clock is the timing ground truth (§7.3); Turn-Taking never reads `turn_complete`. Interrupted turns record played/unplayed ms; drill-down shows what the caller actually heard. The scripted-interruption axis (§11.4) turns this from anecdote into a measured, regression-tested behavior |
| 2 | **Two VADs race** (a client/simulator-side VAD emitting signals against Gemini's semantic VAD produces false-positive turn events) | The simulator has no VAD by design; turn policy is playout-driven (§7.4). If a user's production client uses its own VAD, that's a production-architecture concern the bench surfaces in docs, not a bench component |
| 3 | **Greedy tool calling from concrete tool names** (imperative names fire on noise/off-topic speech; abstracting the name + enum-encoding semantics cut spurious calls ~99%→~1% in the field) | Onboarding lint (§4.3) + Tool Call Validity diagnostic (§9.7) + noise perturbation: run the name-variant A/B under the noise axis and read the spurious-call rate directly |
| 4 | **System instruction re-billed every turn; big instructions also degrade instruction-following** ("lost in the middle") | Per-trial token cost as a first-class metric; prompt-chaining variants as `agent_configs`; Faithfulness + Progression + cost jointly quantify the trade |
| 5 | **Interruptions cancel pending tool calls**; un-rolled-back writes corrupt final state | Mock executor implements rollback on `tool_call_cancellation`; task-completion hash makes any leak loudly visible |
| 6 | **Async tool calls + silence** (long tool latency with no filler = dead air) | Tool-turn latency scored on the lenient curve but *scored* (§9.4); function-response `scheduling` (SILENT/WHEN_IDLE/INTERRUPT) is an `agent_config` axis; filler-speech behavior visible in drill-down audio |
| 7 | **Choppy playback / burst arrival** distorting perceived timing | Jitter buffer in the bus with fixed target depth; buffer underruns logged as bench-health events, excluded from agent scores |
| 8 | **Session/connection limits** (~10-min connection, `goAway`, ~15-min audio context) | Trials target ≤ 10 min; transparent resumption enabled with handle persistence and replay; resumed trials flagged; `goAway` handled proactively |
| 9a | **Uplink must never go silent** (discovered during live bring-up): Gemini's server VAD detects end-of-speech from the *continuing* stream; if the client stops sending frames after an utterance, end-of-speech is never detected, the model never replies, and the server closes the socket (code 1000) | The audio bus runs a **SilenceKeeper**: chain-transformed silence streamed at real-time rate whenever the pacer is idle (also gives §11.2 noise-through-silence for free, and keeps the user WAV timeline-aligned) |
| 9b | **Simulator brain calls can hang** (observed live: one generate_content never returned, stalling the trial to deadline) | Every brain call carries a 45 s timeout + one retry, emits `sim_brain_start/end/timeout` bus events; double failure → `end_reason=sim_error`, which the validation gate treats as an infra rerun |
| 9c | **Model endpoint split**: Live API is regional (`us-central1`); current text/TTS models (incl. the brain model) resolve on the `global` endpoint | Two genai clients per trial worker — regional for the Live session, global for brain/TTS/judges |
| 9 | **Noise/denoising trade-offs** (aggressive denoising makes speech feeble and increases misinterpretation) | The bench evaluates the agent *as configured*; if a production pipeline includes a denoiser, model it as part of the perturbation chain (apply the denoiser to the noisy signal before sending) so the bench tests the real input path |

---

## Appendix A — LiveConnectConfig reference for evaluation

```python
from google import genai
from google.genai import types

client = genai.Client(vertexai=True, project=PROJECT, location="us-central1")

config = types.LiveConnectConfig(
    response_modalities=["AUDIO"],                      # native-audio: audio out only
    system_instruction=agent_config.system_instruction, # the variable under test
    tools=agent_config.tools,                           # all mocks, declared up front
    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                voice_name=agent_config.voice)),        # 30 HD voices available
        language_code=agent_config.language,            # 24 languages
    ),
    input_audio_transcription={},                       # always on (bench artifact)
    output_audio_transcription={},                      # always on (bench artifact)
    realtime_input_config=types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            # A/B axis; Vertex defaults: sensitivities LOW
            start_of_speech_sensitivity=agent_config.vad.start_sensitivity,
            end_of_speech_sensitivity=agent_config.vad.end_sensitivity,
            prefix_padding_ms=agent_config.vad.prefix_padding_ms,
            silence_duration_ms=agent_config.vad.silence_duration_ms,
        ),
        # activity_handling / turn_coverage: further A/B axes
    ),
    session_resumption=types.SessionResumptionConfig(transparent=True),
    enable_affective_dialog=agent_config.affective,     # GA native-audio feature
    # proactivity=types.ProactivityConfig(proactive_audio=True),  # Preview — mark runs
    temperature=agent_config.temperature,
    seed=agent_config.seed,                             # optional; record either way
    # thinking_config: NEVER — unsupported on this model
    # translation_config: rejected on Vertex
)

async with client.aio.live.connect(
    model="gemini-live-2.5-flash-native-audio", config=config
) as session:
    ...  # §7.2 receive-loop discipline: outer loop; receive() drains ONE turn
```

Media invariants: uphill `audio/pcm;rate=16000` (16-bit LE mono, 20–40 ms chunks, wall-clock paced); downhill 24 kHz 16-bit LE PCM.

## Appendix B — Data schemas (abbreviated)

```
Scenario {
  scenario_id, domain, intent_type: single|multi|adversarial,
  user_goal: text, decision_tree: node[], persona_id,
  entities: [{type, value, spoken_style}],
  initial_db: json, ground_truth_db: json, expected_tool_calls: [...],
  auth_requirements: {...}, review: {status, reviewer, stress_test: {model, passed}}
}
Trial {
  trial_id, run_id, scenario_id, agent_config_id, perturbation_id, trial_index,
  state: queued|running|completed|validating|scored|failed_infra,
  rerun_count, resumed: bool, model_versions: {live, sim_brain, tts, judges{...}},
  artifacts: {user_wav, agent_wav, audit_log, bus_events, final_db},
  usage: {input_tokens, output_tokens, per_modality, cost_usd},
  validation: {valid_end, behavioral_fidelity: {flags[], rationale}, speech_fidelity_user},
  scores: {task_completion, faithfulness, speech_fidelity, turn_taking,
           progression, conciseness, diagnostics{...}, rationales{...}},
  passes: {eva_a: bool, eva_x: bool}
}
Run {
  run_id, agent_config_ids[], scenario_set, perturbations[], k_clean, k_perturbed,
  thresholds: {metric: τ}, estimates: {trials, cost}, actuals: {...},
  aggregates: {per config × condition: {eva_a: {pass@1,@k,^k, ci}, eva_x: {...}}}
}
```

## Appendix C — Judge prompt skeletons

All judges: temperature 0, JSON-schema-constrained output, rationale-first ordering (analysis before verdict), pinned model + prompt hash in trial metadata.

**Behavioral Fidelity (gate):** inputs = 5 corruption-type definitions, scenario (goal/decision tree/tools), full trace incl. tool calls. Output = `{corruption_analysis: {type: text}×5, flags: {type: bool}×5, overall_valid: bool}`.

**User Speech Fidelity (gate, audio):** per user turn — intended text + user-channel audio segment. Output = `{turn_ratings: [{turn, rating: 1|2|3, entity_issues: [...]}], min_rating}`. Entities and major content only; disfluencies don't demote below 2.

**Faithfulness:** inputs = system instruction + policies, trace, goal. "Identify every agent statement or action not grounded in policy, tool output, or user input. Mishearing counts: this agent processes audio directly." Output = `{violations: [{turn, quote, ground: none|contradicted, severity}], rating: 1|2|3}`.

**Speech Fidelity (agent, audio, S2S variant):** inputs = agent-channel audio per turn, entity registry (expected values + sources: user turn / tool response), interruption annotations. "Verify each entity utterance character by character. Do not penalize content in turns marked likely-cut-off beyond the played duration." Output = `{entities: [{value, spoken_correctly: bool, heard_as}], score: [0,1]}`.

**Progression / Conciseness / Speakability:** trace(+durations) in; `{rating: 1|2|3, evidence: [...]}` out; conciseness prompt judges *for the ear* (options per turn, questions per turn, seconds per turn).

---

*Sources: EVA-Bench (arXiv 2605.13841v2, ServiceNow, 2026 — framework, metrics, thresholds, validation design, findings); Google Cloud Vertex AI Live API documentation and `google-genai` SDK behavior as catalogued in `research/gemini-live-vertex-native-audio.md`; field implementation lessons from `research/gemini-live-add-best-practices.md` (internal; customer references redacted).*
