# Archived pre-remediation design history

> **HISTORICAL / NON-AUTHORITATIVE.** The documents in
> `pre-remediation/` preserve design inputs and a contemporaneous audio report.
> They are not current specifications, release records, qualification evidence,
> or permission to deploy or run paid services.

## Provenance and precedence

The five archived files are byte-for-byte copies from Git ref
`wip/preserve-20260823-pre-remediation`, commit
`67ff745034b8e5407a187fd1e751881f76423e8c`.

| Original path | Archived path | Git blob OID |
|---|---|---|
| `docs/voice-realism-fix-plan-v2-live-simulator.md` | `pre-remediation/voice-realism-fix-plan-v2-live-simulator.md` | `bf32fa4ebb6ad3964aa51101568cf9f964185bb1` |
| `docs/voice-realism-research-report.md` | `pre-remediation/voice-realism-research-report.md` | `6787b46520380912425304d98891824fc851237d` |
| `docs/realism-fix-plan.md` | `pre-remediation/realism-fix-plan.md` | `d36b75c17b763d0c3ccf8b2a1d43e0526609f47b` |
| `docs/realism-v010-plan.md` | `pre-remediation/realism-v010-plan.md` | `d2c4138c0eaeb8da6b7a9e91ae985df829cc6d33` |
| `docs/audio-qualification-v0.11.10.md` | `pre-remediation/audio-qualification-v0.11.10.md` | `bfb74573ecaa3da6e82fe5c54519113e8ce95424` |

Where an archived document conflicts with a current repository authority, the
current authority governs. Links, paths, status labels, model availability, and
line references inside the archive reflect their historical moment and may be
obsolete or dangling.

This README is the editable interpretive layer. The five archived byte streams
must never be edited; `tests/test_design_history.py` enforces their identity
against the live preservation ref and the OIDs above.

### Fresh-clone prerequisite

The preservation branch and annotated tag must be published alongside the
closure branch before CI or another fresh clone can run the live-ref test:

```bash
git push origin \
  refs/heads/wip/preserve-20260823-pre-remediation \
  refs/tags/wip-preserve-20260823-pre-remediation
```

Do not weaken or skip the test when the ref is absent. Publishing these refs is
an explicit repository operation, not performed by documentation restoration.

## Current authority

- [Operational runbook](../runbook.md)
- [Condition-evidence development boundary](../../qualification/condition-evidence/README.md)
- Traycer epic `0b71f621-70ae-44d2-be33-9d7d7a27b459`:
  - `artifacts/debates/remediation-strategy/final-synthesis/index.md`
  - `artifacts/debates/live-condition-evidence/final-synthesis/index.md`
  - `artifacts/plans/stage1-benchmark-contract/index.md`
  - `artifacts/plans/stage1-benchmark-contract/qualification-rollout/index.md`

The Traycer entries are logical artifact paths within that epic, not
host-specific filesystem links.

## Per-document status

### `voice-realism-fix-plan-v2-live-simulator.md`

- **Original purpose:** Record the August 2026 feasibility findings and proposed
  architecture for a Vertex Live native caller simulator while keeping the
  evaluated-agent model fixed.
- **Superseded today by:** The remediation and condition-evidence syntheses, the
  Stage 1 benchmark-contract plan, the current runbook, and implemented code.
- **Historically true:** It preserves the design boundary and feasibility evidence
  that informed the remediation work at the preservation snapshot.
- **Invalid as current evidence:** Its candidate recommendations, driver choices,
  qualification sequence, and implementation status are not current release truth
  and cannot pass or block a release.

### `voice-realism-research-report.md`

- **Original purpose:** Diagnose causal, conversational, acoustic, capture, and
  study-design limitations in the then-current evaluator.
- **Superseded today by:** The final remediation synthesis, Stage 1 plans, current
  runbook, and the reconstructed implementation.
- **Historically true:** It preserves the research questions and code-state audit
  that shaped the later architecture.
- **Invalid as current evidence:** File references and implementation findings are
  snapshot-specific; proposed metrics or study designs are not completed
  qualification evidence or present release status.

### `realism-fix-plan.md`

- **Original purpose:** Serve as the v0.9.0 deployment-faithful playback and human
  caller implementation plan.
- **Superseded today by:** The current code, runbook, remediation synthesis, and
  Stage 1 benchmark-contract plan.
- **Historically true:** It records the verified findings and accepted workstreams
  used during the v0.9.0 phase.
- **Invalid as current evidence:** “Approved plan of record” describes its
  historical moment only; it is not a current default, release record, or
  qualification verdict.

### `realism-v010-plan.md`

- **Original purpose:** Record the v0.10.0 in-distribution realism and EVA-Bench
  parity workstreams.
- **Superseded today by:** The current implementation, runbook, remediation
  synthesis, and Stage 1 plans.
- **Historically true:** It preserves the paper-parity audit and task inventory
  used during the v0.10.0 phase.
- **Invalid as current evidence:** Its “plan of record” label, task state,
  thresholds, and release framing are historical and cannot establish current
  compatibility or qualification.

### `audio-qualification-v0.11.10.md`

- **Original purpose:** Record the clean-cell v0.11.10 run, transport observations,
  scores, and same-family Gemini audio review reported on 23 August 2026.
- **Superseded today by:** The digest-bound release/evidence contract, current
  runbook, condition-evidence development boundary, and the future paired-seed
  perturbation qualification milestone.
- **Historically true:** It faithfully preserves the contemporaneous report of the
  run and its then-recorded identifiers and measurements.
- **Invalid as current evidence:** It is a single clean-cell trial (`k=1`) with a
  correlated same-family/self-review, no variance replication, no out-of-family or
  human corroboration, and no current hash chain binding the review to immutable
  waveform bytes. It cannot pass or block any current release and is not
  variance-grade evidence.
