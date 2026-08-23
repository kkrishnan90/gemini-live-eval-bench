# Audio qualification — v0.11.10

Date: 2026-08-23  
Project: `account-pocs`  
Release: `v0.11.10-live-empty-cycle-recovery-20260823-0352`

## Qualification run

- Run: `e2e-clean-audio-v01110-1787457589`
- Trial: `e2e-clean-audio-v01110-1787457589-audio-integrity-agent-hi-v6-1787457589-audio-integrity-incentive-hi-006-1787457589-clean-t0`
- Evaluated model: `gemini-live-2.5-flash-native-audio` (unchanged)
- Caller simulator: Vertex Gemini Live native audio, controlled explicit-VAD mode, voice `Aoede`
- Result: `scored`, `goal_resolved`, `rerun_count=0`, `failed_infra=0`
- Gate: all gates passed; behavioral and speech-fidelity validation passed
- Scores: every reported benchmark score and diagnostic equals `1.0`

## Clean-slate proof before deployment

The orchestrator was made inert before cleanup. The five application tables
(`trials`, `runs`, `scenarios`, `agent_configs`, and `generation_jobs`) were
truncated and verified at zero. The artifact bucket and BigQuery scoring
dataset were verified empty. Both bench Pub/Sub subscriptions were sought to
the same UTC cutoff before the release was deployed.

## Transport and recording proof

- Manifest format: v3
- Mixed recording: mono PCM S16LE, 24 kHz, 50.319458 seconds
- User track: mono PCM S16LE, 16 kHz, 50.319437 seconds
- Agent/as-heard tracks: mono PCM S16LE, 24 kHz, 50.319417 seconds
- Maximum channel-duration difference: less than one 24 kHz sample
- User turns: 4 starts / 4 ends, every `underrun_ms=0`
- Agent turns: 4 starts / 4 ends, every `starved_ms=0`
- Interruptions: 0
- Pre-action caller audio discarded: 0 bytes
- Incomplete caller audio rejected: 0 bytes
- Caller resampling: continuous polyphase on every audible turn
- Browser playback: reached `0:50.3 / 0:50.3` and returned to Play with
  `end: goal_resolved`

The fifth simulator action is a tool-only `end_call`; it intentionally adds no
caller waveform after the already audible thanks and the agent's final
`आपका दिन शुभ हो!`. It is not a truncated spoken turn.

## Independent Vertex Gemini 3.7 Flash audio review

The exact `conversation.wav` bytes were submitted as `audio/wav` through the
Vertex-only `google-genai` SDK (`vertexai=True`, project `account-pocs`, global
endpoint) to `gemini-3.7-flash`. OpenCode's binary-file attachment path was
not used for the verdict because it rejected WAV and therefore did not listen
to the audio.

Six independent review prompts inspected the whole waveform:

| Reviewer focus | Verdict | Confidence | Issues |
|---|---:|---:|---:|
| Truncation / missing tails | PASS | 0.98 | 0 |
| Splices / seams / resampling artifacts | PASS | 0.98 | 0 |
| Prosody / synthesized tells | PASS | 0.98 | 0 |
| Turn-taking / gaps / overlap | PASS | 0.98 | 0 |
| Acoustic and channel coherence | PASS | 0.95 | 0 |
| Skeptical holistic release blocker | PASS | 0.98 | 0 |

An additional truncation-only request independently reported eight complete
utterances out of eight with confidence `1.0`.

## Root causes fixed in this qualification chain

1. Stateless packet-by-packet sample-rate conversion created audible seams;
   caller uplink now uses a continuous per-utterance streaming resampler.
2. Clean runs instantiated acoustic echo, feeding model playout back into the
   Live input and causing false self-barge-ins; echo is now an explicit stress
   perturbation and is absent from clean cells.
3. Future identity values were exposed on the generic opening action, and the
   validator could require those deferred digits in the opening; the state
   controller now exposes no global entity catalog on the implicit opening and
   enforces literals only on narrow authored decision actions.
4. Duplicate `get_next_caller_action` calls reset the pending confirmation;
   duplicate requests now preserve state and require `confirm_caller_action`.
5. A confirmed but empty Vertex receive cycle could exhaust the internal drain
   loop and fail the whole run; the controller now issues a bounded audible-
   action reprompt and allows additional internal receive cycles.

This document proves the clean qualification cell. Barge-in, telephony, echo,
traffic, crowd, and other perturbations remain separate stress conditions and
must be interpreted according to their intended audible effects rather than
as clean-baseline behavior.
