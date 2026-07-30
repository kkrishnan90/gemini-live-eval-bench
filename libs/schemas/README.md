# eval-schemas

Pydantic v2 models for every Live Eval Bench artifact (reference doc Appendix B):

- `scenario` — `Scenario`, `Persona`, `EntitySpec`, decision tree, review + stress test
- `agent_config` — `AgentConfig` (voice/VAD/tools) and the §4.3 `UseCase` onboarding input contract
- `trial` — `Trial` with lifecycle `TrialState`, artifacts, usage, validation gates, scores, passes
- `run` — `Run` with EVA-Bench default thresholds and per-config/condition aggregates
- `events` — `BusEvent` / `AuditEvent` for the two §7.5 log streams (permissive: extra fields allowed)
- `perturbation` — `PerturbationSpec` (accent, noise, degradation, behavior, barge-in, seed)

All artifact models forbid extra fields; event models allow them. Golden JSON
fixtures live in `tests/fixtures/` with round-trip tests.

```bash
uv run pytest libs/schemas
```
