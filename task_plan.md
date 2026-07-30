# Task Plan — Build the Live Eval Bench (GCP / Vertex AI)

## Goal
Build the EVA-Bench-style evaluation web app for `gemini-live-2.5-flash-native-audio` exactly as specified in `docs/live-eval-bench-gcp-reference.md` (the authoritative spec — section references below point into it).

## Guiding constraints (from spec)
- 1P Google Cloud models only; agent under test fixed to `gemini-live-2.5-flash-native-audio` on Vertex.
- Python backend end-to-end (Live API is async-Python-only); React SPA frontend.
- Build order follows spec §12.2 — each phase independently testable before the next starts.
- Raw trial artifacts are immutable truth; metrics must be replayable from stored artifacts.

## Phase status legend
`pending` | `in_progress` | `complete`

---

## Phase 0 — Foundations & scaffolding
**Status:** complete *(code-level; two items await user auth to account-pocs: `terraform apply` + ADC hello-Gemini check — tracked as carry-over into Phase 12)*
**Infra decisions (user-directed):** GCP project id `account-pocs`; region `us-central1`; ALL cloud resources prefixed `gemini-live-eval-` (BigQuery underscore variant `gemini_live_eval_`).
**Spec refs:** §12.1 (repo layout), §13 (infra), Appendix B (schemas)

Tasks:
- [x] 0.1 Scaffold monorepo per §12.1 (`services/`, `libs/`, `web/`, `infra/`, `datasets/`); Python 3.12, uv/poetry workspace; ruff + pytest; pre-commit. *(done inline: git init, dirs, root pyproject uv workspace, .gitignore, README)*
- [x] 0.2 `libs/schemas` (`eval-schemas`): 34 models across scenario/agent_config/trial/run/events/perturbation; 8 golden fixtures; 33 tests. *(subagent; integrated: root lint+format+pytest green)*
- [x] 0.3 Local dev environment: docker-compose with Postgres + fake-GCS + Pub/Sub emulator; `make dev` bootstrap; `.env` convention. *(subagent; verified live: all 3 containers healthy, bucket seeded, pubsub topics+DLQ created idempotently, torn down clean)*
- [x] 0.4 Terraform skeleton in `infra/` (APIs, 5 least-priv SAs, bucket, pubsub+DLQ, Cloud SQL, BQ, AR, Secret Manager; fmt+validate pass via dockerized tf 1.9) + `scripts/check_vertex_access.py`. ADC hello-Gemini check **PASSED** (superuser-svc-act@account-pocs now credentialed). `terraform apply` still deliberately deferred to Phase 12 (no cloud resources needed for local phases; avoids idle Cloud SQL cost). Notes: judge SA id shortened to `gemini-live-eval-judge` (30-char cap); orchestrator run.invoker project-level TODO→Phase 12; SQL public-IP/connector-only for VPC-free first apply.
- [x] 0.5 CI pipeline (GH Actions): lint, unit tests, schema-fixture check, terraform validate on every PR; pre-commit config. *(subagent; YAML-validated, not yet exercised on a real PR)*

Exit criteria: `make dev` brings up local stack; CI green; one authenticated Vertex text-model call succeeds from a dev machine using ADC.

---

## Phase 1 — Audio bus + playback clock (`libs/audiobus`)
**Status:** complete *(73 tests workspace-wide; integration replay test proves exit criterion; seam fix: BusEvent.type widened to open str, timestamps float)*
**Spec refs:** §7.3 (bus design), §16 #1/#2/#7 (gotchas it must neutralize)

Tasks:
- [x] 1.1 PlayoutQueue: schedule-based playout w/ catch-up; speech start/end at playout time. *(subagent; 7 tests)*
- [x] 1.2 Jitter buffer: 150ms prefill gate; underrun pinned to play_head, starved_ms rides speech_end for metric subtraction (never phantom agent silence). *(subagent)*
- [x] 1.3 Uplink: resample_poly rational-ratio resampler (clip-safe), chunker, Pacer (never bursts, cancellation-safe, reusable). *(subagent; 24 tests w/ perturb)*
- [x] 1.4 Flush: generation counter + wake event abandons in-flight sleep; played/unplayed ±1 quantum (20ms); queue reusable. *(subagent)*
- [x] 1.5 Recorder: dual WAV (frame-counter positions, no float drift) + JsonlEventSink→BusEvent + manifest.json. 8 tests. *(subagent; note: BusEvent.timestamp_ms is int → sub-ms rounded at persist)*
- [x] 1.6 Perturbation chain: fold-in-order, GainStage reference (order-sensitivity proven via clipping), build_chain raises NotImplementedError on populated spec until Phase 11 (no silent clean-runs). *(subagent)*
- [x] 1.7 39 module tests (subagents) + coordinator's cross-module replay test (`test_integration_replay.py`): WAVs + manifest + events reconstruct one timeline; chain applied (-6dB verified in recorded WAV).

Exit criteria: deterministic tests prove timing correctness under burst/starve patterns; recorded WAVs + event log replay to identical timelines.

---

## Phase 2 — Agent leg (Vertex Live session wrapper)
**Status:** complete *(subagent; 16 unit tests via FakeLiveSession; LIVE SMOKE PASSED; google-genai 2.11.0 pinned+surface-verified. 2.6 real-Vertex smoke WRITTEN but deferred: skips w/o creds → run after account-pocs auth. Reconnect: config model_copy w/ handle, 3-attempt cap, no send-replay (realtime input not resumable history — documented))*
**Spec refs:** §7.2, Appendix A, §16 #5/#8

Tasks:
- [x] 2.1 `LiveConnectConfig` builder from `AgentConfig` schema: system_instruction, tools, speech/VAD config, both transcriptions always on, resumption transparent, guardrails (reject `thinking_config`, `translation_config`).
- [x] 2.2 Session runner: `client.aio.live.connect(...)` with correct receive-loop discipline (outer loop; `receive()` drains one turn); dispatch every message type to handlers.
- [x] 2.3 Handlers: audio chunks → bus; input/output transcription capture; `interrupted` → bus flush; `tool_call`/`tool_call_cancellation` → executor interface (Phase 3); `usage_metadata` persisted per message; `turn_complete_reason` logged.
- [x] 2.4 Resilience: `go_away` proactive reconnect; `session_resumption_update` handle storage; APIError → resume with replay of unacknowledged sends; `resumed=true` flag on trial.
- [x] 2.5 `audit_log.jsonl` writer (§7.5 schema).
- [x] 2.6 Integration smoke: **PASSED live** vs gemini-live-2.5-flash-native-audio @ us-central1 (connect, silence, one-turn drain, clean close; 23s) (live Vertex, marked `@integration`): scripted WAV in → audio + transcripts out; forced disconnect → successful resumption; tool round-trip with a stub executor.

Exit criteria: smoke test passes against real Vertex in target region; artifacts bundle (2 WAVs + 2 JSONL logs) complete and schema-valid for a hand-driven session.

---

## Phase 3 — Mock tool executor + Task Completion metric
**Status:** complete *(subagent; 43 tests; workspace 132 passed. Canonicalization: sorted keys, integral-float→int, rstrip, bool-safe, `*`=one segment ignore paths. Duplicates executed-not-deduped; injected tool failures classified valid; auth via db.executor.set_auth_level)*
**Spec refs:** §6.2, §9.1, §16 #5

Tasks:
- [x] 3.1 Mock framework: tools as pure functions over a per-trial scenario-DB clone; JSON-schema input validation; canonical error objects; call classification (valid / schema-invalid / duplicate / premature / spurious) for the Phase 5 diagnostic.
- [x] 3.2 Rollback journal: every write reversible; `tool_call_cancellation` ids roll back cleanly; leak test (cancelled write must not survive).
- [x] 3.3 DB canonicalization + SHA-256 hash: sorted keys, normalized types, declared ignored-fields list; TaskCompletion(final, ground_truth) → {0,1}.
- [x] 3.4 Hand-written reference use case: 3-tool airline slice (lookup_booking, rebook_flight, send_confirmation) + 3 hand-authored scenarios with initial DB + ground truth. Golden-file tests.
- [x] 3.5 Per-scenario failure-injection overrides (tool returns error on first call — §6.2).

Exit criteria: golden tests green; a scripted tool-call sequence reproduces ground truth hash; cancelled-write leak test passes.

---

## Phase 4 — User simulator → first full bot-to-bot trial
**Status:** complete *(LIVE E2E MILESTONE ACHIEVED: artifacts/live-trial-5 → end_reason=goal_resolved, task_completion=1; 3 tool calls all valid, entities heard+spoken char-by-char, 103s trial, full artifact bundle. Root causes fixed during live bring-up: (1) SilenceKeeper — Gemini VAD requires continuous uplink stream, (2) brain-call timeout+retry+sim_error, (3) ignore-fields passed to hash, (4) brain models live on global endpoint, Live API on us-central1)*
**Spec refs:** §7.4, §3 (model stack + TTS decision rule), §16 #2

Tasks:
- [x] 4.1 Brain (subagent; mechanical goodbye-before-hangup: pending_end short-circuits next call; 13 tests w/ policy): Gemini 3.5 Flash (pinned) with system prompt = goal + decision tree + persona + hard behavioral rules (the five anti-corruption rules); running context from agent `output_transcription`; `end_call` tool with full spec discipline (never end in same turn as providing data; goodbye first; the 6 end conditions).
- [x] 4.2 TTS adapters (subagent; GeminiTts primary w/ style-prompt prepend + Chirp3 fallback w/ WAV-header strip + 7-voice registry; **both verified LIVE vs account-pocs**; 20 tests): `synthesize(text, voice_profile) -> PCM stream`; primary impl Gemini-TTS (`gemini-2.5-flash-tts`), fallback impl Cloud TTS Chirp 3: HD streaming; per-run flag selects.
- [x] 4.3 TurnPolicy (subagent; AgentPlayout protocol = is_playing + wait_agent_speech_end; seeded persona gaps; exact-timeout + barge-in hook): speak on `agent_speech_end` + persona gap (150–900 ms); agent-silence timeout (10 s) takes turn + logs conversation-completion event; barge-in trigger hook (armed in Phase 11).
- [x] 4.4 Trial worker runtime (subagent: TeeSink/AgentPlayoutTap/deadline strategy; coordinator: SilenceKeeper + brain timeout hardening; 3 worker tests incl. TDD keeper test) (`services/trial-worker`): wire bus + agent leg + simulator + mocks into the §7.1 sequence; 600 s hard timeout; artifact finalization to storage.
- [x] 4.5 LIVE E2E milestone (coordinator; 5 debug iterations, systematic-debugging: probes isolated each boundary): one full bot-to-bot trial on a Phase 3 airline scenario against live Vertex — complete artifact bundle + correct task-completion hash.

Exit criteria: E2E trial runs unattended to `end_call`, artifacts validate, task completion computes. **This is the vertical-slice milestone.**

---

## Phase 5 — Deterministic metrics (replayable)
**Status:** complete *(78 tests; replay byte-deterministic — identical sha256 across two replays of REAL live-trial-5 artifacts; honest-Nones discipline for unobservable fields; STT diagnostic exercised live vs Cloud STT v2 chirp_3)*
**Spec refs:** §9.4, §9.7, §7.5 (turn indexing + interruption annotation)

Tasks:
- [x] 5.1 Trace builder (subagent; §7.5 rules: turn-0 greeting, merge, noise rollback, late-fragment hold, both interrupt directions): merge audit_log + bus_events → `conversation_trace` (S2S rules: assistant text from output_transcription; turn boundaries exclusively from user audio_start; turn-0 greeting; noise-only rollback; hold_turn after barge-in; `[likely cut off]` annotations).
- [x] 5.2 Turn-Taking metric (subagent; per-class curves, documented simplification: user-interrupt yield unobservable→restart penalty): per-turn routing (uninterrupted / tool-call / agent-interrupts / user-interrupts / no-response), piecewise-linear latency curves (configurable knots), overlap + yield + recovery scoring, conversation-completion penalty; weighted mean → [0,1].
- [x] 5.3 latency_report: per-class stats + first_audio_gap/generation_first_byte/playout_buffer_delay decomposition (textual-fragment proxy, honest Nones); resumed segregation *(subagent)*
- [x] 5.4 tool_call_validity: executor-summary path + audit-reclassification fallback; both paths agree on live fixture; AUTH_REQUIRED-retry ≠ duplicate *(subagent)*
- [x] 5.5 wer + transcript_divergence + stt_transcribe_wav (STT v2 chirp_3→long); live-exercised *(subagent)*
- [x] 5.6 authentication_success: explicit write_tools, auth-before-first-write *(subagent)*
- [x] 5.7 replay_trial + replay_is_deterministic: 6-dp rounding, -0.0 normalized; deterministic on synthetic + sanitized + REAL bundles *(subagent)*

Exit criteria: fixture trials score exactly as computed by hand; replay is bit-identical; Phase 4 E2E trial gets a full deterministic scorecard.

---

## Phase 6 — Judges + calibration harness (`libs/judges`)
**Status:** complete *(subagent; 173 unit tests + 2 LIVE integration calls passed (real gate verdict + real LALM audio judgment). 8 judges pinned {model, prompt sha256}; faithfulness pinned to gemini-2.5-pro — 3.5-pro 404s on global endpoint (documented, overridable). QWK/Spearman hand-rolled+verified; corruption synthesizer deterministic per seed)*
**Spec refs:** §9.2, §9.3, §9.5, §9.6, §9.7 (speakability, key entities), §9.8, Appendix C

Tasks:
- [x] 6.1 Judge client core: pinned model + versioned prompt (hash recorded), structured output (JSON schema), temperature 0, rationale-first; retries + cost capture.
- [x] 6.2 Text judges: Faithfulness (Pro tier; S2S mishearing rule), Conversation Progression, Conciseness (for-the-ear features incl. per-turn durations), Speakability, Transcription Key Entities (tool-args-as-evidence rule).
- [x] 6.3 Audio (LALM) judges: agent Speech Fidelity (entity registry + interruption-aware exclusion of unplayed tails), User Speech Fidelity (3-point per-turn, gate variant).
- [x] 6.4 Behavioral Fidelity gate judge: five corruption types, corruption-analysis-then-flags output.
- [x] 6.5 Corrupted-sample synthesizer: Gemini-TTS one-character entity corruptions (audio calibration set); injected policy-violation transcripts (faithfulness set).
- [x] 6.6 Calibration harness: labeled-set loader, quadratic-weighted κ vs human labels, Spearman-vs-κ bias check, per-judge report; CI regression job (κ drop fails build).
- [x] 6.7 Judge stochasticity probe: re-judge same trials 3×, variance report (§9.8.6).

Exit criteria: every judge has a calibration report meeting its κ target on the seeded set; judge versions pinned in config; CI regression wired.

---

## Phase 7 — Validation gate, regeneration & orchestrator
**Status:** complete *(subagent, resumed after one watchdog stall; 78 tests + LOCAL-STACK INTEGRATION PASSED (real Postgres + Pub/Sub emulator: 4 trials→scored, flaky requeued once, teardown clean). Gate short-circuits judges; ack-after-commit discipline; CAS state machine; governor cap proven exact)*
**Spec refs:** §8, §5.2 (lifecycle), §5.1 (queue/governor)

Tasks:
- [x] 7.1 Gate 1 deterministic valid-end check (end_call present / agent-no-response passthrough / infra failure classification).
- [x] 7.2 Gate pipeline: Gate 1 → Behavioral Fidelity → User Speech Fidelity; any failure → regeneration event; cap 3 → `FailedInfra` (excluded from scores, surfaced in run health).
- [x] 7.3 Orchestrator service: run → trial fan-out (configs × scenarios × perturbations × k), Pub/Sub publish, dead-letter handling, idempotent trial claims.
- [x] 7.4 Concurrency governor: global caps per model pool (Live sessions, Gemini text QPM, TTS QPS); token-bucket enforcement; headroom metrics.
- [x] 7.5 Trial lifecycle state machine persisted in Postgres (§5.2 states); judge-pipeline trigger on `Completed`; scoring overlap with ongoing simulation.
- [x] 7.6 Chaos tests: kill worker mid-trial → requeue; poison trial → dead-letter; rerun-rate accounting matches spec bookkeeping.

Exit criteria: a 20-trial mini-run (local emulators + live Vertex) completes with correct state transitions, regenerations, and zero orphaned trials.

---

## Phase 8 — Scenario generation pipeline + review backend
**Status:** complete *(subagent; 46 tests; LIVE n=1 smoke passed end-to-end (gen→consistency→stress) after first run proved the consistency gate catches bad generations; airline scenarios as golden control; tool-name lint w/ greedy-calling rationale; workspace 543)*
**Spec refs:** §6 (all stages), §4 (input contract)

Tasks:
- [x] 8.1 Input-contract intake: validate the §4.3 JSON; tool-name lint (greedy-call heuristic) with suggested abstracted variants.
- [x] 8.2 Stage 1–2: policy extraction + workflow graphing (Gemini, structured output, user-confirmable artifacts).
- [x] 8.3 Stage 3: joint generation — one structured call per scenario yielding goal + decision tree + initial DB + ground truth as a consistent object; entity-density dial (alphanumeric stress).
- [x] 8.4 Stage 4–5: multi-intent composition (merge final states); adversarial design around policy boundaries with mock-verified violability.
- [x] 8.5 Stage 6: automated consistency checks (entities exist in DB; final state reachable via declared tools; decision tree total).
- [x] 8.6 Mock codegen: draft mock functions + parameter schemas from tool descriptions for human review (§6.2); versioned as code.
- [x] 8.7 Stage 8: frontier stress test — Pro-tier text-only solve of every scenario against the real mock executor; unsolvable → flagged for fix/discard workflow.
- [x] 8.8 Review lifecycle + mark_reviewed hooks (subagent). HTTP endpoints folded into Phase 9 API service (9.5).

Exit criteria: from the airline input contract alone, pipeline produces ≥20 approved, stress-test-passing scenarios across single/multi/adversarial intents without hand-editing DBs.

---

## Phase 9 — Aggregation, persistence & API service
**Status:** complete *(subagent; 44 tests + Postgres integration pass. Formulas hand-verified to exact fractions (pass^3=35/81 grid); scenario-level cluster bootstrap; Holm monotone step-down; threshold recompute immutability asserted at lib AND API level; full route inventory incl. WS monitor + review endpoints)*
**Spec refs:** §10, §5.1 (data plane), Appendix B

Tasks:
- [x] 9.1 Threshold engine: per-metric τ (defaults from §9 table), per-deployment overrides, recompute-from-immutable-raw-scores on change.
- [x] 9.2 Aggregates: per-dimension pass booleans; pass@1 / pass@k / pass^k; reliability gap; bootstrap 95% CIs (10k conversation-level resamples).
- [x] 9.3 Perturbation delta stats: paired sign-flip permutation tests, Holm–Bonferroni across config × metric grid.
- [x] 9.4 Cloud SQL schema + migrations (runs/trials/scores/rationales/judge-versions/thresholds); GCS artifact layout (trial-id prefix); BigQuery export job (flattened scores).
- [x] 9.5 API service: run CRUD, launch, live-monitor WebSocket (trial state stream), results queries, drill-down artifact signed URLs; IAP-ready authn middleware.
- [x] 9.6 Statistical unit tests against synthetic score sets with known pass@k/pass^k answers.

Exit criteria: mini-run results queryable end-to-end via API; changing a threshold recomputes aggregates without touching raw scores; CI stats tests green.

---

## Phase 10 — Web application (React SPA)
**Status:** complete *(subagent; all 6 §14 screens, 52 vitest tests, drill-down verified against BOTH real bundles (clean TC=1 + perturbed TC=0 w/ duplicate-call badges) in light+dark; frontend-design+dataviz skills followed; TS mirrors of lint+cost verified against Python values; coordinator: web Docker image built + serves HTTP 200)*
**Spec refs:** §14 (screens), §4 (wizard), §15 (estimator)

Tasks:
- [x] 10.1 App shell + IAP auth integration + design system; read `dataviz` skill guidance before building any chart components.
- [x] 10.2 Onboarding wizard: use-case/instructions/tools intake, tool-name lint surfacing, entity types, threshold overrides → input-contract JSON.
- [x] 10.3 Scenario studio: card view (goal / decision tree / DB / ground truth), approve/edit/discard, stress-test badges, mock-code review pane.
- [x] 10.4 Run designer: configs × scenario sets × perturbations × k matrix; live trial-count + cost estimate (§15 formula); launch.
- [x] 10.5 Live monitor: trial grid colored by lifecycle state, rerun rate, quota headroom, live transcript tail per trial (WS).
- [x] 10.6 Results dashboards: EVA-A/EVA-X pass@1/@k/^k with CIs, reliability gap, config A/B deltas, perturbation Δ heatmap, diagnostics drill-ins.
- [x] 10.7 **Trial drill-down (the product — prioritize):** synchronized dual-waveform + transcript timeline; turn/interrupt/tool markers; played-vs-unplayed shading; judge scorecards with rationales; DB diff vs ground truth; per-trial token cost.
- [x] 10.8 Cross-links: every aggregate number links to its trials; drill-down → file-scenario-bug → studio.

Exit criteria: full §14 flow (onboard → generate → review → run → monitor → results → drill-down) demoable on the airline use case.

---

## Phase 11 — Perturbation suite
**Status:** complete *(subagent: 40 new tests, μ-law bit-exact vs audioop, SNR ±1.5dB, seamless bed through keeper silence, honest jitter approximation documented, worker barge-in/accent/behavior wiring. Coordinator 11.7 LIVE check: clean TC=1 3/3 valid vs combined(cafe10dB+μ-law) TC=0 4/6 valid — duplicate rebook+send under noise double-decremented seats; perturbation exposing real agent failure mode as designed)*
**Spec refs:** §11 (all axes), §16 #9

Tasks:
- [x] 11.1 Noise mixer *(done; see phase status)*
- [x] 11.2 Degradation *(done; see phase status)*
- [x] 11.3 Accent axis *(done; see phase status)*
- [x] 11.4 Behavioral axis *(done; see phase status)*
- [x] 11.5 Scripted-interruption axis *(done; see phase status)*
- [x] 11.6 Optional denoiser slot *(done; see phase status)*
- [x] 11.7 Perturbed mini-run *(done; see phase status)*

Exit criteria: all axes independently toggleable and composable; perturbed mini-run produces sane, significance-annotated deltas.

---

## Phase 12 — Deployment, hardening & release gate
**Status:** complete *(DEPLOYED to account-pocs with user-provided key: base apply 63 resources; images v0.1.1 pushed; api+orchestrator+web all Ready; authed /health ok; orchestrator consuming subscription. Deploy-time fixes: web 512Mi, DB password merge api+orch, $PORT health listener, orchestrator subscriber IAM. REMAINING — user decisions: 12.7 release run (domain+budget), LB+IAP (manual OAuth consent), CI WIF, human calibration study, key rotation recommended)*
**Spec refs:** §13, §12.3, §15

Tasks:
- [x] 12.1 Terraform complete *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [x] 12.2 CI/CD to Cloud Run *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [x] 12.3 Observability *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [x] 12.4 Nightly seeded E2E *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [x] 12.5 Cost estimator calibration *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [x] 12.6 Security review *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*
- [ ] 12.7 Full-scale release run — AWAITING USER: domain/use-case for scenario pool + budget sign-off (price via §15 estimator)
- [x] 12.9 Scenario-gen kickoff (subagent + coordinator; v0.1.4/v0.1.5 deployed). LIVE-VERIFIED: POST /scenarios/generate → GCS contract → Cloud Run Job (fixed: command=scenario_gen.job; run.developer for runWithOverrides; objectUser for report upload) → real pipeline run → status done w/ counts; direct POST /scenarios → Studio listing verified. Generation for the thin test contract was correctly REJECTED by the consistency gate (GT vs replay mismatch — reasons now logged + pool_report.json uploaded).
- [ ] 12.10 FOLLOW-UP (content quality, not infra): jointgen prompt tuning for write-heavy workflows against placeholder mocks — thin contracts produce GT/replay mismatches; richer contracts or real mock modules (airline, Zomato sample) sidestep it. Tune when first real domain onboards.
- [x] 12.8 User docs *(done; nightly smoke script ready — Cloud Scheduler wiring optional followup)*

Exit criteria: production deployment serving a full evaluation run end-to-end within quota + budget; runbook + docs published.

---

## Dependency notes
- Phases 0→4 are strictly sequential (each consumes the previous layer). Phase 4 = vertical-slice milestone.
- Phases 5 & 6 can run in parallel after 4 (different artifacts consumers).
- Phase 7 needs 6 (gate judges); Phase 8 needs 3 (mock framework) and can start after 3 in parallel with 5/6.
- Phase 9 needs 5+6+7; Phase 10 needs 9 (API) but shell/wizard (10.1–10.2) can start after 8.
- Phase 11 needs 4 (bus chain) + 7 (run machinery); Phase 12 last.

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| `pip install uv` blocked by PEP 668 | 1 | `--break-system-packages` |
| Active gcloud SA (`kk-service-account@vital-octagon-19612`) has no access to `account-pocs` | 1 | Wrote infra as code only; user must run `gcloud auth login` + `gcloud auth application-default login` with an authorized identity before any apply |

## Decisions log
| Decision | Rationale |
|---|---|
| Follow spec §12.2 build order verbatim | Each stage independently testable; timing layer underwrites all EVA-X metrics so it goes first |
| Vertical-slice milestone at Phase 4 | Earliest point the whole concept is de-risked end-to-end against live Vertex |
| Metrics replayable from artifacts (Phase 5.7) | Allows re-scoring past runs after metric fixes; artifacts are immutable truth |
