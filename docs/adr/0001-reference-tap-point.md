# ADR 0001: Reference Tap Point for Acoustic Perspective

**Status:** Accepted

**Date:** 2026-08-24

---

## Context

The realism gap analysis (docs/realism-gap-analysis-2026-08-24.md §2 finding 1) identifies a foundational architectural flaw: `conversation.wav` currently collapses two incompatible acoustic perspectives into a fabricated third perspective that no microphone could ever capture. Specifically:

- **Model's ear (uplink, channel 0):** Receives the caller's voice as degraded by the full perturbation chain (AGC, Room IR, Noise, MicChannel, μ-law codec).
- **Caller's ear (downlink, channel 1):** Receives the agent's pristine, unperturbed 24 kHz speech.

These two signals are summed into a stereo pair at fixed weights (0.68/0.34), which creates a "third perspective" that represents neither party's actual experience. The code claims this mix mirrors "what a call recorder in the room would capture" (recorder.py:202–204), and the UI describes the top lane as "what the caller said," but both claims are false. A real call recorder placed in one room hears one person's voice through the actual room acoustics, not a weighted sum of degraded and pristine signals from different ends of a telephone connection.

This ambiguity cascades through the entire evaluation pipeline:

- **Whose acoustic experience is the reference?** The specification is undefined, blocking all downstream perspective-dependent choices (leg balance, judge assignment, playback honesty).
- **Phase 3 re-evaluation of judges:** Until this is resolved, it is unclear whether judges should be assigned to the model's degraded-ear diagnostic leg (which the agent actually heard) or the caller's clean-ear diagnostic leg (which the caller actually heard) or the fabricated third perspective.
- **ABX corpus design:** The reference corpus for real-world calibration cannot be recorded because there is no physical tap point corresponding to the current mixed perspective.

The spec's §3 "Flaw 3 — End-of-turn detection is untested by construction" reinforces this: turn boundaries in the current synthetic audio are acoustically cleaner than any real call, making direct perceptual comparison invalid. A real reference corpus must be recorded at a specific, physically achievable tap point; only then can the bench truthfully render both synthetic and real audio through the same acoustic channel model.

---

## Decision

**Adopt trunk-tap recording as the authoritative reference acoustic perspective.**

Specifically:

1. **Trunk tap:** Dual-channel recording of a telephone call at the SIP boundary (where both the caller leg and agent leg cross the trunk), capturing both directions as they are delivered by the network — codec, jitter, loss, echo, delay, and all — into a single stereo pair (channel 0 = caller uplink, channel 1 = agent downlink).

2. **Format:** 8 kHz μ-law (G.711), dual-channel stereo, as delivered by the trunk. This is the physical standard on most PSTN/SIP gateways; it eliminates codec renegotiation and layer-boundary ambiguity.

3. **Perspective definition:** The trunk tap represents **the dual-leg telephony channel as both legs experience it**. The caller hears the downlink (agent leg); the agent hears the uplink (caller leg); a call recorder at the trunk hears both simultaneously. This is the only perspective that:
   - Is physically realizable (actual trunk recordings exist in carrier archives and can be legally obtained under discovery/research partnerships).
   - Is codec-consistent (no uplink-only or downlink-only distortion inconsistencies).
   - Supports honest dual-ear playback (judges can hear the caller's degraded experience in one channel, the agent's degraded experience in the other, without fabrication).

---

## Alternatives Considered and Rejected

### 1. Caller-handset capture (handset-only perspective)
**Why rejected:** Unrenderable device diversity. Real-world callers use phones, speakerphones, Bluetooth earbuds, car systems, and headsets — each with different acoustic coloration (handheld −15 to −20 dBFS, speakerphone −25 dB + room reverb, earbud A2DP collapse, car 40–80 dB ambient). No single microphone position represents the population. Synthetic caller audio cannot be encoded as "what a real caller heard" without specifying (and recording) the exact device; this becomes infeasible for a benchmark that must be reproducible across sessions and labs.

### 2. Agent-leg-only (downlink-only perspective)
**Why rejected:** Hides the caller's experience. The agent's ear (hearing the degraded uplink) is only one half of the conversation. From this perspective alone, the reviewer cannot judge whether the model's VAD, interruption detection, or turn-taking decisions make sense given what the model actually heard — but the model's behavior must be evaluated against what the caller *actually said*, not what the agent *heard the caller say*. This asymmetry makes it impossible to distinguish agent errors from channel artifacts. Moreover, real benchmark judges need to evaluate both what happened and why it happened; the agent-leg-only view obscures causation.

### 3. Diagnostic mix (the current 0.68/0.34 stereo pair)
**Why rejected:** Not physical, enables logical errors in playback honesty, and creates undefined truth. No microphone anywhere records this perspective. Keeping this as the reference guarantees that:
   - Every replay will be a heuristic reconstruction (as found in current artifact bundles where user WAV durations drift by 2–17 seconds from bus time).
   - Judges cannot reliably distinguish between channel impairments (real) and recording artifacts (fabricated).
   - Downstream decisions about who the reference is "for" (model, caller, or reviewer) remain undefined, blocking Phase 3 re-evaluation, playback honesty audits, and corpus design.

The 0.68/0.34 mix was a practical choice when the infrastructure could not cleanly separate legs (pre-v0.8 gap-fill-dicing era). Now that `user.wav` is acoustically faithful (§2 "What is faithful"), there is no technical reason to preserve this mix. Its only defense is "we have always done it this way."

---

## Consequences

### 1. Phase 3 Master Renders at Trunk
Once the trunk tap is adopted, the primary master `conversation.wav` (or equivalent) will be re-rendered as a stereo pair of the trunk-tap channels, not a weighted sum. The same codec chain and perturbation stages apply symmetrically to both directions.

### 2. ABX Reference Corpus Recorded at Trunk
Real-world calibration (realism-gap-analysis §7 Step 0.1) becomes feasible: humans record 50–100 calls through a SIP trunk (e.g., Twilio Elastic SIP with dual-channel recording enabled) and upload them to the reference corpus (docs/reference-corpus.md). These real trunk-tap calls become the target for synthetic statistics matching (dGSLM-style duration distributions, event rates, overlap percentages — see §7 realism_kpis.py targets table).

### 3. Judges Stay on Diagnostic Legs until Phase 3 Re-evaluation
Until Phase 3, judges (whether human ABX panels or LLM-based) continue to operate on the model-ear and caller-ear diagnostic legs (if those are needed for intermediate iteration). But the **primary published master and the reference corpus both refer to trunk-tap perspective**. This ensures:
   - Playback fidelity claims are truthful ("you are hearing two real sides of a real call, as they occurred").
   - Corpus statistics can be directly compared to synthetic KPIs without perspective-translation errors.
   - Future re-training and re-evaluation use a consistent, physical reference frame.

### 4. Implications for Recording and Playback Infrastructure
- **Recorder:** Continue capturing both `user.wav` (caller's speech as the model heard it) and `agent.wav` (agent's speech as the caller heard it), but mark the master perspective in the manifest as `trunk_tap` not `fabricated_diagnostic_mix`.
- **Playback:** Render both channels through the same acoustic model (full-duplex, symmetric treatment of codec/loss/echo/delay on both directions) to maintain the dual-leg telephone experience.
- **Transport and UI:** Remove claims that the mix represents any single party's ear; be explicit that this is a telephony-standard dual-channel trunk tap, where the caller hears channel 1 and the agent hears channel 0 (or vice versa depending on frame of reference).

---

## Rationale

This decision is driven by the principle of **falsifiability and physical grounding**. The current mix is unfalsifiable — it has no real-world counterpart, so no corpus can validate it, and no playback claim can be honest. Adopting the trunk tap:

1. **Makes realism measurable:** Real trunk-tap calls become the ground truth; synthetic KPIs are compared to real statistics; the gate is numeric and testable.
2. **Separates concerns:** Acoustic realism (is the call channel realistic?) vs. behavioral realism (is the agent's policy realistic?) can be audited independently.
3. **Enables Phase 3 human evaluation:** ABX judges can compare whole synthetic calls (with known bugs/artifacts) to whole real calls (ground truth) and identify which cues give away the synthetic calls. This per-cue error taxonomy then drives the backlog.
4. **Supports reproducibility:** Future researchers can record their own trunk-tap calls and compare them to our synthetic calls using the same KPI framework, without reverse-engineering our undocumented perspective choices.

---

## Related Issues

- **Realism Gap Analysis (§2 Finding 1):** Identifies the current mix as a "fabricated third perspective."
- **Realism Gap Analysis (§3 Flaw 5 — Circularity):** Notes that the v0.11.10 qualification (which used this mix) is declared invalid by the design-history README itself due to same-family bias and no human corroboration.
- **Reference Corpus Runbook (docs/reference-corpus.md):** Specifies the Twilio Elastic SIP dual-channel recording format (8 kHz, stereo, channel 0 = caller, channel 1 = agent) that exactly matches this ADR's trunk-tap definition.
- **Phase 0 Human Actions (docs/phase0-human-actions.md):** Item 1 (record reference corpus) and Item 2 (run P0 baseline ABX) depend on this ADR being accepted.

---

## Sign-Off

This ADR is accepted as the authoritative definition of the eval bench's acoustic reference perspective as of 2026-08-24. All downstream work (corpus recording, synthetic renderings, judge assignment, playback UI) must reference this decision.
