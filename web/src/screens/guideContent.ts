/**
 * Guide tab content: the step-by-step walkthrough (Part 1) and the glossary
 * (Part 2). Pure data — the Guide screen renders and filters it, tests assert
 * against it. Copy is written for a non-ML product manager and mirrors the
 * exact wording the app uses elsewhere (reliability-gap banner, lane labels,
 * feasibility badges) so terms match what users see on the other screens.
 */

export interface GuideStep {
  n: number
  title: string
  route: string
  routeLabel: string
  doThis: string
  behind: string
  check: string
}

export interface GlossaryTerm {
  /** Stable anchor id, e.g. "pass-at-1" → /guide#pass-at-1 */
  id: string
  term: string
  def: string
  why: string
}

export interface GlossaryGroup {
  id: string
  title: string
  terms: GlossaryTerm[]
}

export const WALKTHROUGH: GuideStep[] = [
  {
    n: 1,
    title: 'Describe your use case',
    route: '/onboarding',
    routeLabel: 'Onboarding wizard',
    doThis:
      'Bring what your team already has: the use case overview, the exact system instruction(s) your agent runs with, its tool definitions, and the entity types it must speak aloud (order IDs, codes). Short on time? The "Load sample" button fills every step with a complete, ready-to-run Zomato delivery-rider example.',
    behind:
      'The wizard assembles everything into one JSON document — the input contract. That contract is the seed for everything the bench generates later: scenarios, personas, mock databases, ground truth, judges.',
    check:
      'Every wizard step validates as you go; the tool-name lint shows no warnings; the contract preview on the last step looks like your production setup.',
  },
  {
    n: 2,
    title: 'Generate test scenarios',
    route: '/onboarding',
    routeLabel: 'Onboarding wizard · Contract step',
    doThis:
      'On the final wizard step, choose how many single-intent, multi-intent and adversarial scenarios you want, then press "Generate scenarios".',
    behind:
      'AI drafts realistic caller situations from your contract — each with a goal, a call script (decision tree), starting data, and an expected outcome. Every draft is checked for internal consistency, then dry-run solved by a strong text model (the feasibility check) so an impossible scenario never counts against your agent.',
    check:
      'The generation job reports done, with counts for generated, passed checks, discarded, and verified solvable. Generation typically takes a few minutes per scenario.',
  },
  {
    n: 3,
    title: 'Review and approve',
    route: '/scenarios',
    routeLabel: 'Scenario studio',
    doThis:
      'Read each card: the caller\'s goal, the call flow, the details the caller must say, and the "Definition of done — what must change". Press "Approve for runs" on the ones you want, "Discard" on the rest.',
    behind:
      'Only approved scenarios can be selected in the run designer. Discarded scenarios are kept for reference but never run. The feasibility badge tells you whether a top model completed the call in a dry run.',
    check:
      'You have a healthy set of approved scenarios (mixing intents), and none of them failed the dry run.',
  },
  {
    n: 4,
    title: 'Design the run',
    route: '/runs/new',
    routeLabel: 'Run designer',
    doThis:
      'Pick the trial matrix: agent config(s) × approved scenarios × audio conditions (perturbations) × repeats (k). Watch the live cost estimate move as you toggle axes, then press "Launch run".',
    behind:
      'The bench plans one trial per combination, repeated k times (clean defaults to k=5, each perturbation to k=3). Every config runs the same scenario subset, so sampling noise cancels when you compare configs.',
    check:
      'Planned trial count and estimated cost look right — the server estimate returned at creation is authoritative.',
  },
  {
    n: 5,
    title: 'Watch it live',
    route: '/runs',
    routeLabel: 'Runs & monitor',
    doThis:
      'Open the monitor for your run. The grid shows one cell per trial, colored by lifecycle state; click a cell for its latest state and, once scored, its metric verdicts.',
    behind:
      'After each call, a validation gate checks the simulation itself was good enough to score; low-quality simulations are re-run automatically (that is the rerun rate). Infrastructure failures are counted separately as failed infra, never against the agent.',
    check:
      'The run finishes with trials scored, a low rerun rate, and zero (or explained) failed-infra trials.',
  },
  {
    n: 6,
    title: 'Read the results',
    route: '/runs',
    routeLabel: 'Runs → Open results',
    doThis:
      'Toggle between EVA-A (Accuracy) and EVA-X (Experience). Read the pass-rate tables, the reliability-gap callout, and the perturbation deltas. Click "View trial report" on any row to see every call behind the number, with pass/fail chips per metric and the judge\'s reasoning.',
    behind:
      'pass@1 is the average call, pass@k the ceiling, pass^k the reliability — all with 95% bootstrap confidence intervals. Perturbation deltas are tested for significance (a star marks the real ones).',
    check:
      'Differences smaller than the CI band are noise. Check the reliability gap before calling a config deployment-ready, not just pass@1.',
  },
  {
    n: 7,
    title: 'Drill into one call',
    route: '/runs',
    routeLabel: 'Results → trial report → a trial id',
    doThis:
      'Open a trial to hear the whole call: synchronized waveforms and transcript on one clock, playback with a "Skip long pauses" toggle, judge scorecards with rationales, and the database diff vs the expected outcome.',
    behind:
      'The top lane is the caller as the agent heard them; the bottom lane is the agent as it was actually played — hatched audio was generated but never heard because the caller interrupted. The DB diff is the deterministic evidence behind task completion.',
    check:
      "For every failing metric, read the judge's rationale and listen to that moment of audio before deciding whether it's a real bug or a scoring quibble.",
  },
]

export const GLOSSARY: GlossaryGroup[] = [
  {
    id: 'core-objects',
    title: 'Core objects',
    terms: [
      {
        id: 'run',
        term: 'Run',
        def: 'One complete evaluation: a batch of simulated calls covering every combination of agent config × scenario × condition you picked, each repeated k times. Everything on the Monitor and Results screens belongs to exactly one run.',
        why: 'The run is the unit you launch, pay for, and compare over time — "did last week\'s prompt change help" is a question about two runs.',
      },
      {
        id: 'trial',
        term: 'Trial',
        def: 'A single simulated phone call inside a run: one scenario, one agent config, one audio condition, one repeat. Each cell in the monitor grid is one trial.',
        why: 'Every score is computed per trial first; all the headline numbers are aggregations of trials.',
      },
      {
        id: 'scenario',
        term: 'Scenario',
        def: 'A realistic caller situation to test: who is calling, what they want, the data that exists before the call, and the outcome that counts as success. Scenarios are AI-drafted from your input contract and human-approved in the Scenario studio.',
        why: 'The variety and realism of your scenarios decide whether the results mean anything about production.',
      },
      {
        id: 'agent-config',
        term: 'Agent config',
        def: 'One variant of the voice agent under test: its system instruction, voice, language and tool definitions. Each config is an A/B arm — the same scenarios run against every config in a run.',
        why: 'Two configs in one run give you a fair prompt-vs-prompt comparison on identical calls.',
      },
      {
        id: 'condition',
        term: 'Condition',
        def: 'The audio environment a trial runs under: either clean (studio-quality audio) or one of the perturbations, like café noise or a telephone line.',
        why: 'Results are reported per condition, so you can see exactly which environments degrade your agent.',
      },
      {
        id: 'persona',
        term: 'Persona',
        def: 'The character the simulated caller plays: their name, mood, speaking style and patience. Personas make calls sound like real customers instead of a script reader.',
        why: 'An agent that only handles calm, precise callers will fail on real ones.',
      },
      {
        id: 'input-contract',
        term: 'Input contract',
        def: 'The single JSON document the onboarding wizard produces: your use case, system instructions, tools, entity types and pass thresholds. It is the seed for everything the bench generates.',
        why: 'Fix the contract and every downstream artifact — scenarios, mock data, judges — is reproducible.',
      },
      {
        id: 'ground-truth',
        term: 'Ground truth ("definition of done")',
        def: 'The expected final state of the scenario\'s database after a successful call — literally what "done" means for that scenario. The studio shows it per scenario as "Definition of done — what must change".',
        why: 'It turns "did the agent finish the job" into a fact check instead of an opinion.',
      },
      {
        id: 'mock-db',
        term: 'Scenario database (mock DB)',
        def: "A small fake database each scenario starts with — orders, accounts, tickets. The agent's tools read and write it during the call, exactly like production systems would.",
        why: 'Comparing the final database to the ground truth gives a deterministic, judge-free completion score.',
      },
      {
        id: 'tool-call',
        term: 'Tools / tool call',
        def: 'Tools are the actions the agent can take — look up an order, issue a refund — each defined by a name, description and parameter schema. A tool call is one use of a tool during a call.',
        why: "Tools are the agent's hands; a missing or malformed call is usually why a scenario fails.",
      },
      {
        id: 'simulator',
        term: 'Simulator (the caller bot)',
        def: 'The synthetic customer that phones your agent. A text "brain" decides what to say next from the scenario script and persona; a synthesized voice (TTS) speaks it into the call.',
        why: 'It makes evaluation repeatable and scalable — hundreds of consistent callers, no humans dialing.',
      },
      {
        id: 'voice-agent-under-test',
        term: 'Voice agent under test',
        def: 'Your actual product: the live speech-to-speech agent configured with your system instruction and tools. It is the only thing being scored.',
        why: 'Everything else — simulator, gate, judges — exists to measure this one system fairly.',
      },
      {
        id: 'entity-type',
        term: 'Entity type',
        def: 'A kind of detail the agent must say out loud correctly — confirmation codes, order IDs, phone numbers — with a format pattern and a spoken style (e.g. character-by-character).',
        why: 'Alphanumeric codes are the dominant speech-fidelity failure mode; declaring them makes the bench test them hard.',
      },
      {
        id: 'intent-type',
        term: 'Intent type',
        def: "How complicated the caller's goal is: single (one request), multi (a multi-step errand), or adversarial (a tricky caller probing the rules and refusal boundaries).",
        why: 'The intent mix sets the difficulty of your scenario set.',
      },
      {
        id: 'decision-tree',
        term: 'Decision tree (call flow)',
        def: 'The scenario\'s branching script for the caller: "if the agent asks X, do Y; if it refuses, push back once". It is what the simulator brain follows.',
        why: 'One scenario can adapt to different agent behavior without a human improvising.',
      },
      {
        id: 'feasibility-check',
        term: 'Feasibility check (dry run)',
        def: 'Before any audio call is paid for, each generated scenario is solved in a text-only dry run by a strong model. Scenarios even a top model cannot complete are flagged for discarding.',
        why: 'It keeps unwinnable scenarios from dragging your agent\'s scores down; the badge "Verified solvable" means the call is achievable.',
      },
    ],
  },
  {
    id: 'scores-stats',
    title: 'Scores & statistics',
    terms: [
      {
        id: 'eva-a',
        term: 'EVA-A (Accuracy)',
        def: 'The "did it do the right things" verdict. A call passes EVA-A only if task completion AND faithfulness AND speech fidelity all pass their thresholds.',
        why: 'One number for correctness: the job got done, nothing untrue was said, and the critical details were spoken right.',
      },
      {
        id: 'eva-x',
        term: 'EVA-X (Experience)',
        def: 'The "did it feel right" verdict. A call passes EVA-X only if turn-taking, conversation progression, conciseness and speech fidelity all pass.',
        why: 'A call can be perfectly correct and still be a miserable experience — EVA-X catches that.',
      },
      {
        id: 'pass-at-1',
        term: 'pass@1',
        def: 'The average call: the fraction of single calls that pass. If a customer phones once, this is roughly their chance of a good call.',
        why: 'It is the headline "how good is it typically" number — but read it next to the reliability gap.',
      },
      {
        id: 'pass-at-k',
        term: 'pass@k',
        def: 'The ceiling: would at least one of k attempts at the same scenario pass? It answers "can the agent do this at all".',
        why: 'High pass@k with low pass^k means the capability exists but does not show up reliably.',
      },
      {
        id: 'pass-hat-k',
        term: 'pass^k',
        def: 'The reliability: do ALL k attempts at the same scenario pass? One bad repeat out of five sinks the scenario.',
        why: 'This is what customers actually experience — the same call going right every time.',
      },
      {
        id: 'reliability-gap',
        term: 'Reliability gap',
        def: 'pass@k minus pass^k. As the results banner puts it: pass@k says "it can"; pass^k says "it does, every time". The gap is the deployment-readiness number.',
        why: 'A change that raises pass@1 but widens this gap made the agent flakier, not better.',
      },
      {
        id: 'confidence-interval',
        term: '95% CI / bootstrap',
        def: 'The uncertainty band around each pass rate, computed by resampling the scenarios thousands of times (a technique called bootstrapping) and seeing how much the number wobbles.',
        why: 'Differences smaller than CI width are noise — never celebrate or panic over a delta inside the band.',
      },
      {
        id: 'n-times-k',
        term: 'N × k',
        def: 'The provenance of every cell: N scenarios, each tried k times. "12 × 5" means 60 calls stand behind that percentage.',
        why: 'It tells you how much evidence a number rests on; small N × k means wide error bands.',
      },
      {
        id: 'threshold',
        term: 'Threshold (τ)',
        def: 'The minimum score a metric must reach for a call to count as passing it — for example faithfulness ≥ 0.5. Changing a threshold recomputes pass/fail from the stored raw scores, without re-running calls.',
        why: 'It separates the raw measurement from your quality bar, and lets you tighten the bar later for free.',
      },
      {
        id: 'holm-bonferroni',
        term: 'Significance / Holm–Bonferroni',
        def: 'When many perturbation deltas are tested at once, a few will look meaningful by pure luck. Holm–Bonferroni is a correction that tightens the test across the whole grid; the star (*) on a delta means it survived.',
        why: 'Only starred deltas are safe to act on — the rest may be coincidence.',
      },
      {
        id: 'perturbation-delta',
        term: 'Perturbation Δ vs clean',
        def: 'How much the pass rate changes going from clean audio to a perturbed condition, compared scenario-by-scenario (paired). A −12% delta under café noise means noise costs you 12 points.',
        why: 'It measures robustness separately from absolute skill: an agent can be great in the quiet and fragile in the wild.',
      },
    ],
  },
  {
    id: 'six-metrics',
    title: 'The six metrics',
    terms: [
      {
        id: 'task-completion',
        term: 'Task completion',
        def: 'Deterministic: after the call, the scenario database must exactly match the expected outcome (the ground truth). No judge is involved — it is a byte-level comparison, shown as a DB diff in the drill-down.',
        why: 'It is unarguable evidence the job actually got done, not just talked about.',
      },
      {
        id: 'faithfulness',
        term: 'Faithfulness',
        def: 'Judge-scored: is everything the agent SAID true to the data and the policy? Scores are 1 (no violations), 0.5 (minor), or 0 (major) — inventing an ETA no tool returned is a major violation.',
        why: 'It catches the most dangerous failure: confident fabrication.',
      },
      {
        id: 'speech-fidelity',
        term: 'Speech fidelity',
        def: 'A judge listens to the audio: were names, IDs and numbers spoken correctly and intelligibly? Text logs cannot catch a garbled confirmation code — only listening can.',
        why: 'A code that is right in the transcript but wrong to the ear still fails the caller.',
      },
      {
        id: 'turn-taking',
        term: 'Turn-taking',
        def: 'Deterministic, from timing alone: response gaps, overlapping speech, and how interruptions were handled. No judge — the clock is the referee.',
        why: 'Long silences and talking over people are the fastest way to lose a caller.',
      },
      {
        id: 'progression',
        term: 'Conversation progression',
        def: 'Judge-scored: does each turn move the call forward? Repeating the same question, looping, or stalling scores badly.',
        why: 'Loops mean long calls, and long calls mean frustrated customers and higher cost.',
      },
      {
        id: 'conciseness',
        term: 'Conciseness',
        def: 'Judge-scored: does the agent say what is needed for the ear, without rambling? Spoken interfaces punish verbosity much harder than text.',
        why: 'Listening is slower than reading — every extra sentence is time the caller cannot skim.',
      },
    ],
  },
  {
    id: 'diagnostics',
    title: 'Diagnostics & run health',
    terms: [
      {
        id: 'tool-call-validity',
        term: 'Tool call validity',
        def: "The fraction of the agent's tool calls that were valid: right schema, called at the right time, no duplicates. Shown per trial in the drill-down.",
        why: 'It locates failures in the acting layer — an agent can sound great while fumbling its tools.',
      },
      {
        id: 'authentication-success',
        term: 'Authentication success',
        def: "Did the agent verify the caller's identity before making changes to their account or order? Scored as a diagnostic signal alongside the six metrics.",
        why: 'Skipping verification is a security-policy failure even when the task itself succeeds.',
      },
      {
        id: 'rerun-rate',
        term: 'Rerun rate',
        def: 'The fraction of trials that had to be re-run because the simulation itself (not the agent) was low quality — see validation gate. Shown as a counter on the monitor.',
        why: 'A high rerun rate means the bench was noisy, not that the agent was bad — but it costs time and money.',
      },
      {
        id: 'failed-infra',
        term: 'failed_infra',
        def: 'A trial that died for infrastructure reasons — a dropped connection, a crashed service. These are excluded from pass rates instead of being counted against the agent.',
        why: 'It keeps blame where it belongs: a flaky network should never look like a flaky agent.',
      },
      {
        id: 'end-reason',
        term: 'End reason',
        def: 'How the call ended: goal_resolved means the caller got what they came for; other values include hangups and timeouts. Shown as a badge in the drill-down.',
        why: 'It is the quickest smell test — a run full of timeouts points at a different problem than a run full of resolved goals.',
      },
      {
        id: 'trial-state',
        term: 'Trial state',
        def: 'The lifecycle of a trial: queued → running → completed → validating → scored, or failed_infra. The monitor colors each grid cell by its state.',
        why: 'One glance at the grid tells you whether a run is flowing, stuck, or bleeding failures.',
      },
      {
        id: 'heartbeat',
        term: 'Heartbeat',
        def: 'A periodic "still alive" message on the monitor\'s live stream, with a timestamp and trial count.',
        why: 'It distinguishes a quiet run from a dead connection.',
      },
      {
        id: 'cost-estimate',
        term: 'Cost estimate (rate card)',
        def: 'The live price preview in the run designer, computed from a rate card of per-minute and per-token prices across the live agent, the simulator, and the judges. The server estimate returned at creation is authoritative.',
        why: 'You should know what a run costs before you press Launch, not after.',
      },
    ],
  },
  {
    id: 'audio-simulation',
    title: 'Audio & simulation',
    terms: [
      {
        id: 'perturbation',
        term: 'Perturbation',
        def: 'Deliberately harder audio for the same scenarios: background noise at 10 dB SNR (café, Indian street traffic with honking, crowded-place chatter, street, office), a telephone line (8 kHz μ-law), a caller who barges in (on every eligible turn, or early — mid-generation), or noise and telephony combined.',
        why: 'Real callers are not in studios — perturbations show how much of your clean-audio quality survives the street.',
      },
      {
        id: 'snr',
        term: 'SNR (signal-to-noise ratio)',
        def: 'How loud the speech is relative to the background noise, measured in decibels. At 10 dB SNR the voice is clearly louder than the café around it, but the noise is very much there.',
        why: 'It is the standard knob for "how noisy" — lower SNR, harder listening.',
      },
      {
        id: 'barge-in',
        term: 'Barge-in',
        def: 'The caller interrupts while the agent is mid-sentence. A good agent stops talking, listens, and adapts instead of ploughing on. On the timeline this is the red triangle: the agent audio was cut mid-playout, and the hatched tail shows what was generated but never heard. The early variant barges in while the model is still generating its answer, before it has said much at all. A different, amber marker — the model yield — is not a barge-in: see its own entry.',
        why: 'Humans interrupt constantly; an agent that cannot yield the floor feels robotic and misses corrections.',
      },
      {
        id: 'model-yield',
        term: 'Model yield (interruption notice)',
        def: 'The Live API server thought it heard the caller speaking while the model was mid-answer, so the model yielded: the answer it was preparing was cancelled and never played. Nothing was cut from the audio you hear. Shown as a hollow amber circle on the timeline, distinct from the red barge-in triangle. In noisy calls you may see these even without a barge-in condition — the background noise makes the model think the caller started talking.',
        why: 'It separates "the caller cut the agent off" (red) from "the model backed off on its own" (amber) — and explains missing answers in noisy trials.',
      },
      {
        id: 'vad',
        term: 'VAD (voice activity detection)',
        def: 'How the model decides you stopped speaking and it is its turn to reply. Too eager and the agent cuts callers off; too slow and every exchange has an awkward pause. When VAD fires while the model is answering — real caller speech or just background noise — the model yields and its in-flight answer is cancelled (the amber model-yield marker).',
        why: 'Most turn-taking failures trace back to VAD behavior under noise.',
      },
      {
        id: 'keeper-silence',
        term: 'Keeper silence / continuous uplink',
        def: "The live audio link must never go quiet: the simulator keeps streaming near-silent audio frames even when the caller is not speaking. Without that continuous uplink, the agent's turn detection (VAD) never fires.",
        why: 'It explains the constant low-level "silence" in recordings and is core plumbing for realistic call timing.',
      },
      {
        id: 'tts',
        term: 'TTS (text-to-speech)',
        def: "The caller's synthesized voice. The simulator brain writes each line; TTS turns it into spoken audio in the persona's voice.",
        why: 'Synthesizing the caller keeps voices consistent across repeats, so differences between trials come from the agent.',
      },
      {
        id: 'as-heard',
        term: 'Transcription — "as heard" vs script',
        def: 'Two versions of what the caller said: the simulator\'s script (what was supposed to be said) and the transcription "as heard by the agent" (what the agent\'s model actually made of the audio). The drill-down shows both when they differ.',
        why: 'It separates "the agent misheard" from "the agent heard fine and mishandled it".',
      },
      {
        id: 'waveform-lanes',
        term: 'Waveform lanes',
        def: 'The drill-down shows both channels of the call on one clock: the top lane is the caller (user · 16 kHz · aligned to bus time), the bottom lane is the agent (24 kHz · as-played).',
        why: 'Seeing both lanes together makes gaps, overlaps and interruptions visible at a glance.',
      },
      {
        id: 'hatched-audio',
        term: 'Hatched audio',
        def: 'On the agent lane, hatched = generated but never heard: audio the model synthesized that was cut off by a barge-in before it played.',
        why: "Only the solid part reached the caller's ear — judge the experience by that, not by what the model intended to say.",
      },
      {
        id: 'sim-brain',
        term: 'Sim brain thinking strip',
        def: 'A thin strip along the caller lane marking when the simulator\'s brain was deciding its next line. That thinking time plus TTS synthesis is the dead air between turns; the "Skip long pauses" toggle jumps over it during playback.',
        why: 'It stops you from blaming the agent for silences the simulator caused.',
      },
      {
        id: 'validation-gate',
        term: 'Validation gate',
        def: 'Three checks before a call is allowed to be scored: the call ended validly, the simulated caller behaved believably, and the caller audio was intelligible. A failed check triggers an automatic rerun, capped at 3 attempts.',
        why: 'Scoring a broken simulation would be pure noise — the gate keeps garbage out of your numbers.',
      },
      {
        id: 'judge',
        term: 'Judge',
        def: 'A pinned LLM that scores the subjective metrics (faithfulness, speech fidelity, progression, conciseness) against a fixed rubric. Its prompt hash is recorded, so every score is traceable to the exact rubric that produced it. Deterministic metrics never use a judge.',
        why: 'Pinning the judge and rubric keeps scores comparable across runs — and auditable when you disagree with one.',
      },
    ],
  },
]

export const GLOSSARY_TERM_COUNT = GLOSSARY.reduce((n, g) => n + g.terms.length, 0)
