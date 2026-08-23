# Live Eval Bench — deployment status

This file no longer declares a hand-maintained deployed version. Mutable prose
was the source of historical component/version skew.

## Authoritative source

- Current pointer:
  `gs://gemini-live-eval-releases-account-pocs/latest.json`
- Immutable records:
  `gs://gemini-live-eval-releases-account-pocs/<release-id>/index.json`
- Authority: source commit plus the four OCI digests in the selected record,
  checked against Cloud Run by `scripts/verify_deployed_release.py`.

## Current attestation

The reconstruction branch has not deployed anything. Existing production
state has not yet been verified by the new digest workflow, so no release is
claimed here. Until the first guarded deployment record exists, production is
`LEGACY / PROVENANCE UNVERIFIED` and cannot receive a benchmark release pass.

## Read-only verification

```sh
gcloud storage cp \
  gs://gemini-live-eval-releases-account-pocs/latest.json release-record.json
uv run python scripts/verify_deployed_release.py \
  --record release-record.json --project account-pocs --region us-central1 \
  --prefix gemini-live-eval
```

The release record's `qualification.release_pass` remains `false` until the
digest-bound Stage 2 qualification matrix and independent evidence contract
are satisfied. A successful deployment verification alone is not a benchmark
qualification.
