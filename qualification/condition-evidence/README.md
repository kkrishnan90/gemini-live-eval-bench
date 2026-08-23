# Condition-evidence development corpus

`development-conformance-v1/` is a small, hand-curated development fixture for
exercising the deterministic matcher and report pipeline. It is not a blinded
human study, a qualification dataset, a naturalness review, or release evidence.
Its manifest permanently records:

- `evidence_grade: development_conformance`
- `release_verdict_authority: false`

The fixture deliberately retains known false-positive and false-negative cases so
CI cannot mistake a self-authored development set for a perfect benchmark.

Generate the descriptive offline report with:

```bash
.venv/bin/python scripts/condition_evidence_report.py \
  qualification/condition-evidence/development-conformance-v1
```

The command verifies every content hash before printing anything. Wilson intervals
are descriptive per-slice uncertainty only; there is no multiplicity correction,
significance test, threshold, pass verdict, or release authority.

A later promotion-grade corpus requires a separately reviewed labeler/procedure
manifest and explicit human threshold approval. Changing an `evidence_grade` string
is insufficient and is rejected by the Commit 8 loader.
