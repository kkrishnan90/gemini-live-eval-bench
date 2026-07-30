# Progress Log — Live Eval Bench

## Session 2026-07-13
- Read EVA-Bench paper (25 pp) + both research docs; wrote analysis (conversation).
- Authored the authoritative spec: `docs/live-eval-bench-gcp-reference.md`.
- Created planning files (13 phases, 0–12).

## Session 2026-07-14
### Phase 0 — COMPLETE (code-level)
- 0.1 inline: git init, monorepo dirs, root pyproject (uv workspace), .gitignore, README. uv installed (`--break-system-packages`).
- 0.2–0.5 via 4 parallel subagents (disjoint file ownership, zero conflicts):
  - 0.2 `libs/schemas`: 34 pydantic models, 8 golden fixtures, 33 tests.
  - 0.3 dev env: compose (postgres/fake-gcs/pubsub-emulator) **verified live**; Makefile; bootstrap script idempotent.
  - 0.4 `infra/` Terraform: fmt+validate PASS (dockerized tf 1.9). Judge SA id shortened to `gemini-live-eval-judge` (30-char cap). SQL public-IP/connector-only for first apply.
  - 0.5 CI (GH Actions 4 jobs) + pre-commit.
- Integration fixes by coordinator: NoReturn import in check_vertex_access.py; ruff-formatted run.py; added root dev deps pytest+pytest-asyncio.
- **Verification: `uvx ruff check .` clean; `uvx ruff format --check .` clean; `uv run pytest -m "not integration" -q` → 33 passed.**
- BLOCKED (user action): gcloud identity has no access to account-pocs → `terraform apply` + ADC hello-Gemini check deferred. User must `gcloud auth login` + `gcloud auth application-default login`.
- Not committed to git — user has not requested commits.

### Phase 1 — in_progress
- Coordinator laid shared contracts: `libs/audiobus/pyproject.toml`, `src/audiobus/types.py` (Clock/VirtualClock/WallClock, EventSink/ListSink, PerturbationStage, constants), minimal `__init__.py`. Import verified.
- 3 parallel subagents dispatched (disjoint modules):
  - A: playout.py (playback clock, jitter buffer, flush/interruption accounting) + tests (1.1/1.2/1.4)
  - B: uplink.py (resampler/chunker/pacer) + perturb.py (chain, build_chain raises on populated spec until Phase 11) + tests (1.3/1.6)
  - C: recorder.py (dual WAV + bus_events.jsonl via eval_schemas.BusEvent + manifest) + tests (1.5)
- Coordinator owns at integration: finalize `__init__.py` re-exports, cross-module replay test (1.7 exit criterion), full-suite run.

### Phase 1 — COMPLETE
- 3 subagents (playout / uplink+perturb / recorder), zero file conflicts.
- Coordinator integration: finalized `__init__.py`; wrote `test_integration_replay.py` (mini-trial on VirtualClock: pace→chain→record + playout→flush→record; WAVs+manifest+events reconstruct one timeline; -6dB chain verified in recorded audio).
- Seam fixed at integration: eval_schemas BusEvent.type enum → open str (+ documented vocabulary incl. agent/user speech start/end), timestamp_ms int → float (sub-ms preserved; removed recorder rounding; updated 1 stale test assertion).
- **Verification: 73 passed workspace-wide; ruff check + format clean.**

### Phase 2 + Phase 3 — in_progress (parallel; independent of each other)
- Phase 2 subagent: services/trial-worker — config_builder (Appendix A discipline), AuditLog, AgentLeg session runner (one-turn receive loops, full message dispatch, resumption w/ handle + capped retries), fakes, unit tests + skip-gracefully integration smoke. google-genai dep added here.
- Phase 3 subagent: libs/mocks — ScenarioDB (rollback journal, canonical SHA-256 hash w/ ignore-fields, diff), MockToolExecutor (5 validity classifications, auth tiers, cancel→rollback, failure injection), task_completion, airline 3-tool reference + 3 scenarios, golden tests.

### Test results
- Root suite after Phase 0: 33 passed.
- Root suite after Phase 1: 73 passed.

### Blockers
- account-pocs auth (user action) — does not block Phases 1–11 local work.

### Phase 2 — COMPLETE (code-level)
- trial-worker: config_builder/AuditLog/AgentLeg/fakes; 16 unit tests; google-genai 2.11.0 pinned (surfaces re-verified vs research doc @2.10.0).
- 2.6 real-Vertex smoke WRITTEN, skips w/o creds; execution deferred to account-pocs auth.
- Workspace: 132 passed, ruff clean.

### Phase 4 — in_progress
- Dispatched parallel: 4.1+4.3 (simulator brain w/ mechanical goodbye-before-hangup + NO-VAD TurnPolicy) and 4.2 (GeminiTtsAdapter primary / Chirp3Adapter fallback + VoiceRegistry).
- 4.4 (trial-worker wiring §7.1) = coordinator work after both land. 4.5 (live E2E) blocked on user auth.
- NOTE for live-verification backlog: Gemini-TTS response shape + "gemini-3.5-flash"/"gemini-2.5-flash-tts" model IDs are ctor params, must be verified once ADC to account-pocs exists.

### Phase 4 — COMPLETE: LIVE E2E MILESTONE 🎯 (2026-07-14)
- artifacts/live-trial-5: end_reason=goal_resolved, task_completion=1. 103s conversation, 3 user turns, 3 tool calls (verify_identity/rebook_flight/send_confirmation) all valid args, entities QF7HK2/Nakamura heard AND spoken char-by-char correctly. Full artifact bundle verified.
- Live-debug findings (systematic-debugging, 5 trials): SilenceKeeper (continuous uplink or VAD never fires — spec §16 #9a + memory saved), brain-call 45s timeout+retry+sim_error (#9b), db_ignore_fields must reach live runner, global-vs-regional endpoint split (#9c).
- Auth unblocked mid-phase: all model IDs live-verified. terraform apply still deferred to Phase 12.
- Suites: 210 passed workspace; ruff+format clean.

### Phase 5 — 5.1/5.2 complete (subagent, 41 tests). Next wave: 5.3–5.7 + Phase 6 judges in parallel.

### Phase 6 — COMPLETE: 8 judges pinned {model, prompt-hash}, 173 tests + 2 LIVE integration passes. Faithfulness→gemini-2.5-pro (3.5-pro 404s on global; in findings).
### Phase 7 — COMPLETE (after 1 watchdog stall + resume w/ timeout discipline): eval-gate + orchestrator; 78 tests; local-stack integration PASSED (compose postgres+pubsub). Workspace 527.
### Phase 8 — in_progress (subagent): scenario-gen pipeline stages 1–8 + live n=1 smoke.
### Phase 8 — COMPLETE: scenario-gen 46 tests; live smoke: consistency gate caught bad generation (by design), fixed prompt, n=1 passed gen→consistency→stress. Workspace 543.
### Phases 9 + 11 — in_progress (parallel subagents). Phase 10 (web) queued behind 9's API; Phase 12 last (incl. deferred terraform apply).
### Phase 9 — COMPLETE: eval-aggregation + services/api; 44 tests + Postgres integration; formulas exact-fraction verified (pass^3=35/81); immutability asserted lib+API.
### Phase 11 — COMPLETE: real perturbation axes (μ-law bit-exact vs audioop; SNR ±1.5dB; bed continuous through keeper silence); worker barge-in/accent/behavior wiring; 40 tests. Coordinator 11.7 LIVE: clean TC=1 3/3valid vs combined(cafe10dB+μ-law) TC=0 4/6valid — DUPLICATE rebook+send under noise double-decremented seats. Perturbation exposed real failure mode. Workspace 632.
### Makefile fix: PUBSUB_EMULATOR_HOST env added to make dev bootstrap (Phase 9 agent's finding).
### Phases 10 + 12-prep — in_progress (parallel): web SPA (frontend-design+dataviz skills mandated) and containers/CloudRun-TF/monitoring/runbook (NO apply — user confirmation required for billable resources).
### Phase 12-prep — COMPLETE (code only, nothing applied): Dockerfiles (api/orchestrator/scenario-gen built+import-checked; web pending SPA), cloudrun.tf/lb.tf/monitoring.tf behind enable_* flags (fmt+validate green), deploy.yml, nightly_smoke.sh, runbook + bring-your-use-case docs.
### Coordinator followups from prep-agent findings (all done): eval-mocks dep declared in trial-worker; empty judge-pipeline dir removed; orchestrator __main__.py entrypoint (ORCH_RESOLVER_MODULE seam, real gate judges); FIXED latent bug: default_trial_runner used global endpoint for the Live client → now regional us-central1 (LIVE_API_LOCATION) + global brain, per findings #9c. 632 green.
### Remaining: Phase 10 web agent in flight. Then: user-gated Phase 12 execution (terraform apply → billable; image push/deploy; 12.7 release run sized via §15 estimator first).
### Phase 10 — COMPLETE: SPA w/ all 6 screens, 52 tests, real-bundle drill-down verified light+dark. Coordinator: web image built (context web/) + serves 200.
### FINAL LOCAL STATE: 632 py tests + 52 web tests green; ruff+format clean; all 4 docker images build. Phases 0–11 complete; Phase 12 prep complete, execution user-gated.

### Phase 12 — DEPLOYED (2026-07-14, user-provided key.json = authorization):
- key.json gitignored+dockerignored immediately; SA activated.
- Base apply: 63 resources. Images v0.1.1 → AR. Services apply after 3 fixes (web 512Mi; DATABASE_URL+DB_PASSWORD merge in api+orchestrator config; orchestrator $PORT health listener; orchestrator SA pubsub.subscriber grant).
- VERIFIED: api/orchestrator/web all Ready; authed /health {"status":"ok"}; orchestrator log "serving on ...trials-worker".
- Open (user decisions): 12.7 release run, enable_lb+IAP (OAuth consent manual), GitHub WIF, human calibration set, ROTATE key.json (private key transited this session).

### Post-deploy session (2026-07-14, cont.)
- FIXED "Could not load runs": nginx /api proxy w/ WS upgrade (API_UPSTREAM env), ENABLE_IAP gated on allow_unauthenticated, API_CREATE_TABLES default-on (scenarios table missing). v0.1.3 deployed; verified: /api/runs 200, /api/scenarios 200, real WS snapshot frame through web origin. User made services public manually → codified as allow_unauthenticated=true (ingress ALL + allUsers) so applies don't revert.
- Health badge "degraded" — transient (cold start/rollover); resolved itself; endpoint 200/70ms.
- 12.9 in flight: scenario-gen kickoff (API endpoint + Cloud Run Job trigger + DB sink + wizard wiring).
### 12.9 — COMPLETE + LIVE-VERIFIED (v0.1.5): kickoff→job→status→DB→Studio all proven. Deploy-time fixes: job command scenario_gen.job (was CLI --help exit 0), run.developer (runWithOverrides), scenario-gen SA objectUser, discard-reason logging + pool_report.json upload. Consistency gate correctly rejected thin-contract generation (12.10 follow-up: jointgen tuning). airline-rebook-simple-001 visible in Studio.
### Zomato deliverable: docs/samples/zomato-rider-support-hi-in.md (hi-IN contract + system instruction + 8 tools + hand-authored multi-intent scenario + adversarial variant + metric-trap analysis; public sources; mock policies flagged fictional).
### Zomato prefill — DEPLOYED v0.1.6 + browser-verified on the live app: "नमूना लोड करें" button fills all wizard steps (full Hindi instruction, 8 tools w/ JSON schemas, 4 entity types, counts 3/1/1, speech_fidelity 0.97); Contract step renders complete §4.3 JSON; Generate enabled. Zomato scenario zomato-rider-closure-helper-001 live in Studio (scripts/build_zomato_scenario.py + docs/samples/*.json persisted). Web tests 60/60.

### Reliability cleanup — DEPLOYED v0.1.9 (2026-07-14)
- Removed 7 dead-lettered unfinished trials and their 2 stale runs (`run-zomato-hi-001`, invalid `run-2026-07-14`) from Cloud SQL; removed 3 superseded failed/stuck generation-job rows; acknowledged all 7 DLQ messages. Retained 5 completed generation jobs, 3 scenarios, and valid config `zomato-rider-hi-v1`.
- API now rejects unknown AgentConfig references before persisting a run. Run Designer loads stored configs and submits selected full AgentConfigs instead of defaulting to nonexistent `baseline-v1`.
- Orchestrator marks nonrecoverable configuration errors and exhausted fifth deliveries `failed_infra` and acks them, preventing forever-`running` rows. `GOVERNOR_LIVE_CAP=3` deployed for audio CPU headroom.
- Terraform applied with `allow_unauthenticated=true`; API + web remain public. Live checks: `/api/health` 200, `/api/runs` empty, DLQ empty, unknown-config POST 422 + no persisted row.
- Verification: 682 Python tests + 60 web tests green; ruff clean; Terraform validate green; production web build green.

### Final pipeline hardening — DEPLOYED v0.3.1 (2026-07-14)
- Stopped and removed all superseded executions, DB rows, queue messages, and GCS prefixes; retained only the approved Zomato scenario/config and the final release evidence.
- Migrated every production text/simulator/judge/generation call to `gemini-3.5-flash` or `gemini-3.1-pro-preview` with HIGH thinking. Live audio remains `gemini-live-2.5-flash-native-audio`; Zomato caller TTS is Chirp 3 HD.
- Fixed lifecycle preflight, governor ordering/cap, transient recovery, Live reconnects, audio timeline alignment, gate slicing, six-metric scoring, GCS artifact upload/signing, judge prompt rendering, and TTS-safe entity delivery.
- Removed the public flight sample/demo and production mock-code exemplar; runnable sample inventory is Zomato-only.
- Made the simulator deterministic and coupled goodbye with `end_call`; completion-state rules reduced the final run to one valid gate regeneration.
- Final live run `run-zomato-e2e-v031`: 5/5 scored, 0 failed_infra, 0 in flight, rerun rate 0.2, 50 GCS objects, five working V4-signed score artifacts, and five results cells.
- Verification: 688 Python tests + 60 web tests, Ruff, production web build, Terraform fmt/validate, public health/IAM, Cloud SQL, GCS, API results, and model/error logs all pass. No browser or Playwright was used.

### Playback fix + clean slate — DEPLOYED v0.3.5 (2026-07-15)
- Root cause of dead drill-down playback in prod: artifacts bucket had no CORS config, so the SPA's cross-origin fetches of V4-signed URLs (WAVs + JSONL) were browser-blocked. Fixed in `infra/storage.tf` (origin `*` — auth lives in the signature), applied via Terraform.
- Signed-URL TTL 900→3600 s (`SIGNED_URL_TTL_SECONDS`, api/app.py); web artifact-links query staleTime 45 min + bundle query keyed on the signed URL so refreshed links re-fetch instead of reusing expired ones.
- Verified e2e with fresh run `run-zomato-verify-v035` (clean, k=1): scored in ~4 min, goal_resolved, six metrics + rationales, results cells; all 10 artifact links 200 **with ACAO** from the web origin; WAVs valid; manifest/bus_events parse into the timeline model. No browser used.
- Clean slate executed after testing: deleted both runs + 6 trials + generation job (Cloud SQL), 5 pending generated scenarios (API), all GCS prefixes; queues/BQ already empty. Retained ONLY the zomato example: approved scenario `zomato-rider-closure-helper-001` + config `zomato-rider-hi-v1` + code-side sample assets. Airline exists only as internal test fixture, not wired.
- Suites: 51 api py tests, 60 web tests, ruff+format, tf fmt/validate all green.

### Five-bug fix sweep — DEPLOYED v0.4.0/v0.4.1 (2026-07-15)
- Bug 1 (perturbations "not applied"): root cause was the per-day run-id 409 — the perturbed launch was never persisted. Pipeline verified correct (post-perturbation user.wav; spectral proof RMS 223.6 vs 0.0). RunDesigner now alerts on 409 + auto-regenerates id.
- Bug 3 (EVA-A ≡ 0): faithfulness rubric re-aligned to the paper (read-back skip w/ matching args = minor; new hash 28f6a67c), expected_tool_calls removed from judge "policies", zomato verify_rider now journals riders.*.verified=true (baseline GT updated repo+DB). Live: EVA-A 0.5 on combined cell; TC=1.0 on previously-impossible scenario.
- Bugs 2/4/5 (UX): "View trial report →" buttons + auto-loaded per-trial records + focus management; per-metric fail chips expanding to judge rationales; diagnostics unfiltered; monitor shows scored summaries; scenario studio single list w/ plain-language chips/labels ("Approve for runs"/"Discarded", "Feasibility check"); wizard counter humanized. Waveform turn bands removed (user-reported dark boxes).
- Reliability: duplicate-execution race fixed (per-execution scratch dirs + scoring/upload derive dir from execution handle; idempotent redelivery skip; post_execution_failure end reason; crash-proof consumer). Raw judge rating+violations persisted in scores.json.
- 4 parallel subagents (frontend / judges / mocks / orchestrator) + coordinator seam fix in scoring.py. Suites: 711 py + 70 web, ruff, tf all green. Validation run 4/4 scored, 0 failed_infra, 2 gate reruns clean.
- Clean slate re-executed: all runs/trials/jobs/generated scenarios + GCS wiped; retained baseline scenario (GT now w/ verified:true) + config.

### Real ambience + player alignment — DEPLOYED v0.4.2 (2026-07-15)
- Noise beds replaced with real CC0 recordings (archive.org Designer's Choice UCS AMBIENCES): cafe babble / street traffic / office room tone, 60s, crossfaded loop; README documents source+license+processing. Live-verified spectrum in perturbed user.wav (speech-band 0.56).
- Player forensics on legacy bundles: user.wav drifted up to 17s behind bus (pre-gap-fill); Transport+Waveform used two different wrong mappings. New web/src/lib/align.ts (origin-exact → energy anchors → identity), Transport rewritten to bus-pinned slices on one clock, waveform painted from the same slices. Skip-long-pauses toggle (default on) + speech/total readout. Transcript merged to one row per utterance (heard-canonical, script as diff line, unified turn numbering). Web 98 tests.
- Gap composition measured: ~0.6-0.8s wait + ~1s brain + 2.5-10s TTS+pace per turn (real latency, streamed real-time). Follow-up: tts_start/tts_end bus events.
- Clean slate re-executed after validation (incl. a pre-fix user run from 06:53 on synthetic beds); only baseline scenario + config remain.

### Natural voice + seamless turns + barge-in paint fix — DEPLOYED v0.5.0/v0.5.1 (2026-07-15)
- Zomato caller: Chirp3-HD (no style control) → gemini-2.5-flash-tts w/ conversational-Hindi style prompt (hi-in-natural-f); Chirp kept only for barge-in runs (§3 rule). Consumer selects per-trial; tested.
- Reply prefetch: brain+TTS run under agent playback tail (drain-done gate; sequential fallback when agent silent). Streaming TTS: synthesize_stream (cumulative resample, guarded prefix) + Pacer.pace_stream (2s prefill, ≥1.25× rate gate, silence-filled underruns reported as underrun_ms). LIVE: gaps 3.7-9.8s → 0.48-1.73s, 0 underruns, TC/gates all healthy.
- Overlap paint artifact: interrupted utterances have no agent_speech_end → index-pairing overlapped spans after a 0ms-played barge-in. timeline.ts closes on interrupted@played_ms, fixes flush-marker parsing (tuples), clamps serial segments; Transport clamps slices (no double-mix). Worker emission + metrics verified correct.
- Suites 720 py + 117 web; validation runs cleaned (user's own run retained).

### Explainability + Guide + generation coherence — DEPLOYED v0.5.2 (2026-07-16)
- "No judge rationale recorded" on 0-scores: task_completion/turn_taking are deterministic — scorecards now explain the computation (TC renders plain-language DB diffs from completion.json; turn-taking shows measured response gaps). Card renamed "Metric scorecards".
- New /guide tab: 7-step walkthrough + searchable 53-term glossary (anchored, plain-language), last in nav.
- Root-cause fix for recurring TC≡0 on generated scenarios: scenario-gen reconciles GTs against the REGISTERED RUNTIME toolset (zomato) w/ registry ignore-fields; generated-mock drafting skipped for registered domains; irreproducible flows discarded w/ reasons. Live heavy-order scenario GT repaired (helper_dispatched→helper_assigned, +verified); post-repair trial TC=1.0.
- Suites: 724 py + 130 web. User's three runs left untouched; validation run v052 cleaned.

### New noise beds + early barge-in + marker split — DEPLOYED v0.6.0 (2026-07-16)
- Real CC-BY beds: traffic-india.wav (Alleppey rush-hour honking; burst-detector segment pick) + crowd-chatter.wav (dense walla). Presets noise-traffic-in-10db / noise-crowd-10db + bargein-early (5-25% of playout → mid-generation server cancellation). RunDesigner + glossary updated.
- Drill-down markers split: caller_bargein (bus cut, red triangle, hatching) vs model_yield (audit VAD notice, hollow amber circle, no hatching), 1s dedupe. timeline.ts attachInterruptions two-pass.
- Live validation 4/4 scored: traffic LF .57/mid .42, crowd speech .61 in user.wav floors; bargein-early: 6 cuts (played 0.5-9.9s, unheard 3.8-9.7s) + server interrupted notices; TC=1.0 despite cuts. Suites 725 py + 141 web. Validation run cleaned.
