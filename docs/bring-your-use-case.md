# Bring Your Use Case

A guide for a **domain team** (airlines, healthcare, ITSM, retail, banking,
telco, …) onboarding a voice agent onto the Live Eval Bench. You bring what
you already have — an overview, your system instruction, your tool
definitions. The bench generates everything else: scenarios, personas, mock
data, ground truth, judges. Spec: `docs/live-eval-bench-gcp-reference.md` §4
(input contract), §6 (generation), §14 (screens).

---

## 1. What you provide (the §4 input contract)

### 1.1 Required — three things

| Input | Form | What the bench does with it |
|---|---|---|
| **Use case overview** | Free text, ½–2 pages: what the assistant does, who calls it, what "resolved" means, key policies, sensitive/refusal boundaries | Seeds scenario generation and the policy spec; drives adversarial scenario design; given to judges as context |
| **System instruction(s)** | The *exact* text your production Live session sends — multiple variants welcome (monolithic vs prompt-chained, tool-name variants) | Becomes an `agent_config` under test; the Faithfulness judge treats it as policy ground truth |
| **Tool definitions** | Name + description (+ JSON parameter schema if you have one; the generator drafts schemas from descriptions for your review) for every tool the agent may call | Declared in `LiveConnectConfig.tools`; drives mock-executor generation and the scenario DB schema. **Every tool is mocked — the bench never touches your real backends** |

Write the overview for a competent outsider. The most valuable sentences are
the ones that define **"resolved"** and the **refusal boundaries** — they
become the goal checks and the adversarial scenarios respectively.

### 1.2 Optional — sensible defaults for everything

| Input | Default if omitted |
|---|---|
| Entity types to stress (confirmation codes, IDs, currency, dates) | Inferred from tool schemas + overview; biased toward alphanumeric entities — the dominant speech-fidelity failure mode |
| Known edge cases / past incidents | None; adversarial scenarios come from policy boundaries only |
| Voice/language/VAD config | Model defaults (Kore-class voice, en-US, Vertex VAD sensitivities LOW) |
| Pass thresholds per metric | EVA-Bench calibrated defaults (§10) — see §5 below before overriding |
| Trial counts | k=5 clean, k=3 per perturbation |
| Persona library | Built-in (patient/impatient, terse/chatty, tech-savvy/confused, formal/casual) |
| Perturbation set | Accent ×2, background noise ×2 (café, street), 8 kHz μ-law telephony, combined |

### 1.3 The JSON the wizard produces

You don't hand-write this — the onboarding wizard emits it — but it's the
contract the pipeline consumes (and what you'd pass to
`python -m scenario_gen --input contract.json`):

```json
{
  "use_case": {
    "name": "Airline customer service",
    "overview": "…free text…",
    "resolution_definition": "…what 'done' means…",
    "policies": ["No compensation to ineligible callers"],
    "entity_types": [
      {"name": "confirmation_code", "pattern": "[A-Z0-9]{6}",
       "spoken_style": "character-by-character"}
    ]
  },
  "agent_configs": [
    {
      "config_id": "baseline-v1",
      "system_instruction": "…",
      "live_connect_overrides": {"speech_config": {"voice_name": "Kore", "language_code": "en-US"}},
      "tools": [{"name": "rebook_flight", "description": "…", "parameters": {"…": "…"}}]
    }
  ]
}
```

---

## 2. The wizard flow (§14 screen 1)

1. **Use case** — paste the overview; the wizard extracts a draft
   `resolution_definition` and policy list for you to correct.
2. **System instruction(s)** — paste each variant; each becomes an
   `agent_config` you can later A/B in the run designer.
3. **Tools** — paste definitions. The **tool-naming lint** runs here: overly
   concrete, imperative names (`take_photo`, `book_now`) make Live models
   fire tools greedily on noise or off-topic speech; in one production
   deployment, abstracting the name and moving semantics into
   enums/descriptions cut spurious calls from ~99% to ~1%. When the lint
   flags a name, accept the suggested abstracted variant **as a second
   `agent_config`** — measuring that A/B (Tool Call Validity, §9.7, under the
   noise perturbation) is exactly what the bench is for.
4. **Entity types** — confirm the inferred list; add formats (patterns and
   `spoken_style`) for anything an agent must read back verbatim.
5. **Thresholds & counts** — keep defaults on a first pass (see §5).

---

## 3. What gets generated (§6 pipeline)

From your contract, the scenario-gen job produces, per scenario:

- **Goal + decision tree** — what the simulated caller wants, including
  branches ("if the 9 AM is sold out, accept the 11 AM").
- **Persona** — voice, patience, verbosity, cooperativeness.
- **Scenario DB** — a synthetic database slice consistent with your tool
  schemas; each trial runs against its own copy, and mocks execute
  deterministically on it.
- **Ground truth** — expected final DB state (task-completion hash), expected
  key entities, expected resolution.
- **Mock tool behaviors** — including error/edge branches.
- Scenario mix: single-intent, multi-intent, and adversarial (policy-boundary
  probing) — plus a **frontier stress test**: a text-only frontier model
  attempts each scenario first; scenarios that a frontier model can't
  navigate are flagged as likely broken, not "hard".

Everything generated contains **synthetic PII only**. Keep real customer
data out of scenario authoring — that's a hard rule, not a suggestion.

---

## 4. Your review responsibilities (§14 screen 2 — scenario studio)

Generated ≠ approved. Before the first real run, a domain expert reviews each
scenario card:

- **Plausibility** — would a real caller do this? Discard fantasy scenarios.
- **Policy correctness** — is the ground-truth outcome actually what your
  policy says? (The generator infers policy; you own it.)
- **Ground-truth exactness** — the expected DB diff and key entities are what
  scoring compares against; an error here becomes a false regression later.
- **Adversarial fairness** — adversarial scenarios should probe the refusal
  boundary, not require mind-reading.
- **Stress-test badge** — scenarios failed by the frontier stress test need a
  human decision: fix or discard, never "leave and see".

Approve/edit/discard per card. Budget roughly a half-day for a 200-scenario
pool; it is the single highest-leverage human hour in the whole pipeline.
When a trial later fails oddly, drill-down → "file scenario bug" loops the
card back here.

---

## 5. Thresholds guidance

Defaults are EVA-Bench-calibrated (§10). Advice:

- **First runs: don't touch them.** Get a baseline, look at drill-downs, and
  only then decide whether a metric is miscalibrated *for your domain* —
  thresholds are versioned config recorded per run, so later changes never
  contaminate history.
- Metrics come in two families: **EVA-A** (task/answer quality: faithfulness,
  progression, task completion…) and **EVA-X** (experience: turn-taking,
  latency, conciseness, speech fidelity…). Tighten EVA-A before EVA-X;
  a fast agent that books the wrong flight is worse than a slow one that
  books the right one.
- **Key-entity accuracy** deserves domain-specific strictness: if a misheard
  confirmation code is a customer-facing incident in your world, raise that
  threshold and add the entity formats in §1.2 so generation stresses them.
- Latency thresholds: tool turns are scored on a **lenient curve** by design
  (§9.4) — long tool latency with silence is penalized, but don't equate the
  tool-turn threshold with the plain-turn threshold.
- Raise `k` (5 → …) only for release gates; `pass^k` (all-k) is your
  reliability bar, `pass@k` your capability bar; the gap between them is the
  reliability gap the bench exists to expose.

---

## 6. What happens next

1. **Run designer** (§14 screen 3): pick configs × scenario sets ×
   perturbations × k; the designer shows trial count + cost estimate live.
2. **Live monitor**: trial-state grid, rerun rate, quota headroom.
3. **Results + drill-down**: pass@1/@k/^k with CIs, config deltas,
   perturbation heatmap — and per-trial synchronized audio + transcript +
   judge rationales + DB diff. The drill-down is the product: every number
   links to the trials behind it.
