# Reference-Corpus Recording Runbook

Human-recorded dual-channel calls for calibrating `eval_metrics.realism_targets`
target bands.  Target: **50–100 calls**, team role-play of the existing
scenario contracts.

---

## 1. Why a reference corpus?

`realism_kpis.py` compares synthetic trial KPIs (speech rate, pause ratio,
filler density, leg loudness delta, SNR, etc.) against literature-sourced
bands frozen in `eval_metrics.realism_targets`.  The corpus calibrates those
bands from *real team-internal calls* on the same Twilio infrastructure the
eval bench uses, eliminating systematic codec/channel bias.

`corpus_kpis.py` processes the corpus WAVs and prints proposed `TargetBand`
lines for human review — it **never** edits `realism_targets.py` automatically.

---

## 2. Recording setup — Twilio Elastic SIP, dual-channel

### 2.1 Trunk configuration

| Parameter | Value |
|-----------|-------|
| SIP trunk | Twilio Elastic SIP Trunk (Voice Intelligence enabled) |
| Recording format | WAV, 8 kHz, 16-bit PCM |
| Channel layout | **Stereo, dual-channel**: channel 0 = caller (user leg), channel 1 = callee (agent leg) |
| Recording trigger | `RecordingStatusCallback` on `in-progress` |
| Storage | GCS bucket `gs://<project>-eval-assets/reference-corpus/v1/` (see §4) |

Enable dual-channel recording in TwiML:

```xml
<Record
  recordingChannels="dual"
  recordingStatusCallback="https://<your-host>/recording-status"
  recordingStatusCallbackEvent="in-progress completed"
/>
```

Or via the Twilio REST API:

```python
call.recordings.create(recording_channels="dual")
```

### 2.2 CORS — GCS bucket

If the SPA or `corpus_kpis.py` fetches WAVs from GCS using signed URLs, the
bucket must have a CORS rule applied:

```json
[{
  "origin": ["*"],
  "method": ["GET", "HEAD"],
  "responseHeader": ["Content-Type", "Range"],
  "maxAgeSeconds": 3600
}]
```

Apply with:

```bash
gcloud storage buckets update gs://<bucket> --cors-file=cors.json
```

---

## 3. Per-call metadata JSON schema

Each recorded WAV **must** have a companion `<filename>.meta.json` in the same
GCS directory.  The schema is strictly typed; omitting a required field makes
`corpus_kpis.py` skip the file with a warning.

```json
{
  "scenario_class": "order-tracking",
  "scene": "cafe",
  "device": "iPhone 14 (built-in mic, speakerphone off)",
  "persona_notes": "Impatient caller, interrupts twice in first minute",
  "consent": "team-internal"
}
```

### Field definitions

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `scenario_class` | `string` | yes | Must match a contract in `scenarios/` |
| `scene` | `string` | yes | Acoustic environment (see `RoomStage.ENVIRONMENTS`) |
| `device` | `string` | yes | Make, model, mic mode |
| `persona_notes` | `string` | yes | Free-text: caller affect, energy, speaking style |
| `consent` | `"team-internal"` | yes | Fixed literal — no public or customer audio |

`consent` must be the literal string `"team-internal"`.  Any other value causes
the ingestion pipeline to reject the file.

---

## 4. GCS layout

```
reference-corpus/
└── v1/
    ├── <scenario_class>__<call_id>.wav       # dual-channel WAV
    ├── <scenario_class>__<call_id>.meta.json # companion metadata
    └── ...
```

**Naming convention**: `<scenario_class>__<call_id>.wav` — two underscores
separate the class prefix from the call identifier.  This matches the
`<class>__<id>.wav` convention expected by `abx_study.py --mode whole_call`.

Example:

```
reference-corpus/v1/
├── order-tracking__20260801-001.wav
├── order-tracking__20260801-001.meta.json
├── order-tracking__20260801-002.wav
├── order-tracking__20260801-002.meta.json
├── appointment-scheduling__20260802-001.wav
└── appointment-scheduling__20260802-001.meta.json
```

---

## 5. Session protocol

1. **Roles**: assign one team member as *caller* and one as *callee / agent
   stand-in*.  The callee reads from the scenario contract; the caller
   role-plays the persona described in `persona_notes`.

2. **Script**: use the scenario contract from `scenarios/<class>.yaml` for the
   agent side.  The caller improvises but stays within the scenario intent.

3. **Duration**: aim for 3–8 minutes per call (enough audio for meaningful KPI
   estimation; too long adds no value).

4. **Environment**: caller should be in the environment described by `scene`
   (e.g. a busy office for `scene=office`).  If that's not possible, note the
   delta in `persona_notes`.

5. **Download and rename**: after Twilio records the WAV, download it and
   rename it to `<scenario_class>__<call_id>.wav`, create the companion
   `.meta.json`, then upload both to the GCS path above.

6. **Minimum corpus**: collect at least **50 calls** spanning ≥ 3 scenario
   classes before running `corpus_kpis.py` to propose target-band updates.
   100 calls is the recommended size for stable band estimation.

---

## 6. Running `corpus_kpis.py`

After downloading a batch of WAVs locally (or mounting the GCS bucket with
`gcsfuse`):

```bash
# Extract KPIs and write JSON
python scripts/corpus_kpis.py /path/to/reference-corpus/v1/ --json corpus_kpis.json

# Review the proposed TargetBand patch printed to stdout, then apply manually:
# edit libs/metrics/src/eval_metrics/realism_targets.py
```

`corpus_kpis.py` processes only the stereo WAVs (channel 0 = user, channel 1 =
agent).  KPIs that require live bus events (speech rate, pause ratio, filler
density, overlap, interruption density, gap timing) are emitted as `null` — they
cannot be computed from a raw recording without speech-activity annotations.

The proposed `TargetBand` lines are **informational only**.  A human must review
the median values, add ±10–20% margin, verify against the literature baseline,
and commit the change to `realism_targets.py` with a meaningful source string.

---

## 7. Quality checklist before committing corpus WAVs

- [ ] WAV is stereo (2 channels), 8 kHz, 16-bit PCM
- [ ] Channel 0 is the caller (user) leg; channel 1 is the agent (callee) leg
- [ ] Companion `.meta.json` passes schema validation (all fields present)
- [ ] `consent` field is exactly `"team-internal"`
- [ ] Duration between 3–8 minutes
- [ ] No PII beyond what the scenario contract requires
- [ ] Filename follows `<scenario_class>__<call_id>.wav` convention
- [ ] File uploaded to `gs://<project>-eval-assets/reference-corpus/v1/`
