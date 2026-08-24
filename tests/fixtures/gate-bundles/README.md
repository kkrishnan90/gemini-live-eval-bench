# Gate-bundle fixtures

These fixtures exist so the `realism-gate` Makefile target can run on CI
without requiring the full `artifacts/` directory (which is gitignored because
it contains large WAV files).

## Provenance

Each sub-directory is a slim copy of the corresponding `artifacts/<bundle>/`
directory, containing **only** the three non-audio files:

| file | purpose |
|------|---------|
| `manifest.json` | trial metadata (format_version, channel info, close time) |
| `bus_events.jsonl` | raw playout bus events (timing, speech spans, interruptions) |
| `audit_log.jsonl` | server-side audit log (yields, transcriptions, tool calls) |

WAV files are intentionally excluded to keep the repository slim.

## Implications

Because WAV files are absent:
- Acoustic KPIs (`snr_db_user`, `leg_loudness_delta_db`) yield `None`.
- These manifests lack `format_version` → bundles are classified as **legacy**.
- Under `--baseline-allow legacy`, missing-evidence acoustic fails downgrade to
  `legacy-skip` (not `fail`), so the gate exits 0 honestly.

## Bundles

- `live-trial-1` — first recorded live trial
- `live-trial-2` — second recorded live trial
- `live-trial-5` — fifth live trial (multi-turn with tool calls)
- `live-pert-combined` — perturbation-combined trial
