"""DB-backed scenario/config resolvers + built-in perturbation presets.

Production wiring for ``default_trial_runner``/``default_gate_runner``:
scenarios come from the API-owned ``scenarios`` table and agent configs from
the ``agent_configs`` table (both written by the api service — see
``services/api/src/api/db_ext.py``). Queries use raw SQL over the SAME async
engine as the TrialStore, so the orchestrator never imports the api package
(the api depends on the orchestrator, not vice versa).

``scenario_resolver``/``config_resolver`` are async; the runners await
awaitable resolver results (and keep accepting plain sync callables, which
tests use). ``perturbation_resolver`` is sync over a small built-in registry
mirroring the ``scripts/run_live_trial.py`` presets — ids are stable:

    D-SNR realistic ladder (C1, listed first — UI order follows registration):
    noise-cafe-6db / noise-street-4db / noise-traffic-in-4db /
    noise-crowd-3db — the realism-critical ≤6 dB conditions.

    Legacy conditions (ids preserved for run-to-run comparability):
    noise         -> noise-cafe-6db      (C1 flip: bare alias now targets the
                                          ladder head; the legacy 10 dB spec
                                          stays alive under noise-cafe-10db)
    telephony     -> telephony-mulaw      (8 kHz mu-law round trip)
    combined      -> combined-cafe10-mulaw
    bargein       -> bargein-p1           (p=1.0, 0.3-0.7 of the agent turn)
    bargein-natural -> bargein-natural-p20 (p=0.2, at most once per call)
    traffic       -> noise-traffic-in-10db (Indian street traffic/honking bed)
    crowd         -> noise-crowd-10db      (crowded-place chatter bed)
    bargein-early -> bargein-early         (p=1.0, 0.05-0.25: mid-generation)

Each spec is registered under BOTH its preset alias and its full id, and
"none" resolves to ``None`` (clean condition).
"""

from __future__ import annotations

import json
from typing import Any

import sqlalchemy as sa
from eval_schemas import (
    AgentConfig,
    BargeInSpec,
    DegradationSpec,
    NoiseSpec,
    PerturbationSpec,
    Scenario,
)
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

__all__ = ["BUILTIN_PERTURBATIONS", "DbResolvers", "resolve_perturbation"]


def _builtin_perturbations() -> dict[str, PerturbationSpec]:
    # C1 (v0.10): the realistic ≤6 dB ladder is registered FIRST so UI
    # listings (which follow insertion order) lead with it; legacy ids stay
    # alive unchanged after it. Only the bare "noise" alias re-targets.
    ladder: list[PerturbationSpec] = [
        # D-SNR realism-critical conditions (finding C1 — beds near real
        # phone-mic level); alias == full id for these presets.
        PerturbationSpec(id="noise-cafe-6db", noise=NoiseSpec(bed="cafe", snr_db=6.0), seed=42),
        PerturbationSpec(
            id="noise-street-4db", noise=NoiseSpec(bed="street", snr_db=4.0), seed=42
        ),
        PerturbationSpec(
            id="noise-traffic-in-4db",
            noise=NoiseSpec(bed="traffic-india", snr_db=4.0),
            seed=42,
        ),
        PerturbationSpec(
            id="noise-crowd-3db", noise=NoiseSpec(bed="crowd-chatter", snr_db=3.0), seed=42
        ),
        # Conversation-realism condition: occasional, semantically plausible
        # overlap rather than a stress cut on every eligible response.
        PerturbationSpec(
            id="bargein-natural-p20",
            barge_in=BargeInSpec(
                prob=0.2,
                min_frac=0.35,
                max_frac=0.7,
                max_per_call=1,
            ),
            seed=42,
        ),
        # Handset/speaker feedback is opt-in. It is a meaningful VAD stressor,
        # but enabling it in the clean baseline causes false self-barge-ins.
        PerturbationSpec(id="echo-handset-28db", acoustic_echo=True, seed=42),
    ]
    legacy: list[PerturbationSpec] = [
        PerturbationSpec(
            id="noise-cafe-10db", noise=NoiseSpec(bed="cafe", snr_db=10.0), seed=42
        ),
        PerturbationSpec(id="telephony-mulaw", degradation=DegradationSpec(mulaw_8k=True), seed=42),
        PerturbationSpec(
            id="combined-cafe10-mulaw",
            noise=NoiseSpec(bed="cafe", snr_db=10.0),
            degradation=DegradationSpec(mulaw_8k=True),
            seed=42,
        ),
        PerturbationSpec(
            id="bargein-p1",
            barge_in=BargeInSpec(prob=1.0, min_frac=0.3, max_frac=0.7),
            seed=42,
        ),
        # Indian traffic-rich street: dense multi-tone honking over road
        # rumble (real recording, datasets/noise/traffic-india.wav).
        PerturbationSpec(
            id="noise-traffic-in-10db",
            noise=NoiseSpec(bed="traffic-india", snr_db=10.0),
            seed=42,
        ),
        # Crowded public place: dense chatter/babble, busier than the cafe
        # walla (real recording, datasets/noise/crowd-chatter.wav).
        PerturbationSpec(
            id="noise-crowd-10db",
            noise=NoiseSpec(bed="crowd-chatter", snr_db=10.0),
            seed=42,
        ),
        # Early/hard barge-in: fires 5-25% into the agent's playout, while
        # the model is typically STILL GENERATING — so the server actually
        # cancels generation (a true mid-generation interruption), unlike
        # bargein-p1 whose 30-70% window usually lands after turn_complete.
        PerturbationSpec(
            id="bargein-early",
            barge_in=BargeInSpec(prob=1.0, min_frac=0.05, max_frac=0.25),
            seed=42,
        ),
    ]
    aliases: dict[str, PerturbationSpec] = {
        # C1 default flip: the bare "noise" alias resolves to the ladder head
        # (cafe @ 6 dB). The legacy 10 dB spec remains reachable via its full
        # id — only the alias target changed.
        "noise": ladder[0],
        "telephony": legacy[1],
        "combined": legacy[2],
        "bargein": legacy[3],
        "bargein-natural": ladder[4],
        "echo": ladder[5],
        "traffic": legacy[4],
        "crowd": legacy[5],
        "bargein-early": legacy[6],
    }
    registry: dict[str, PerturbationSpec] = {}
    for spec in (*ladder, *legacy):
        registry[spec.id] = spec
    for alias, spec in aliases.items():
        registry.setdefault(alias, spec)
    return registry


#: preset alias AND full spec id -> PerturbationSpec (ids kept stable with
#: scripts/run_live_trial.py so historical trial rows stay resolvable).
BUILTIN_PERTURBATIONS: dict[str, PerturbationSpec] = _builtin_perturbations()


def resolve_perturbation(perturbation_id: str) -> PerturbationSpec | None:
    """Sync built-in perturbation lookup ("none" -> clean/None)."""
    if perturbation_id in (None, "", "none", "clean"):
        return None
    spec = BUILTIN_PERTURBATIONS.get(perturbation_id)
    if spec is None:
        raise LookupError(
            f"unknown perturbation id {perturbation_id!r}; known ids: "
            f"{', '.join(sorted(BUILTIN_PERTURBATIONS))} (or 'none')"
        )
    return spec.model_copy(deep=True)


def _payload(row: Any) -> dict[str, Any]:
    """Raw-SQL JSON columns come back as dicts (psycopg/JSON-aware paths) or
    as serialized strings (aiosqlite, asyncpg jsonb without a codec)."""
    value = row[0]
    return json.loads(value) if isinstance(value, str) else value


class DbResolvers:
    """Resolver bundle over the shared eval schema (one async engine)."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine
        self._session = async_sessionmaker(engine, expire_on_commit=False)

    async def scenario_resolver(self, scenario_id: str) -> Scenario:
        async with self._session() as session:
            row = (
                await session.execute(
                    sa.text("SELECT payload FROM scenarios WHERE scenario_id = :sid"),
                    {"sid": scenario_id},
                )
            ).first()
        if row is None:
            raise LookupError(
                f"scenario {scenario_id!r} not found in the scenarios table "
                "(POST it to /scenarios first)"
            )
        return Scenario.model_validate(_payload(row))

    async def config_resolver(self, agent_config_id: str) -> AgentConfig:
        async with self._session() as session:
            row = (
                await session.execute(
                    sa.text("SELECT payload FROM agent_configs WHERE config_id = :cid"),
                    {"cid": agent_config_id},
                )
            ).first()
        if row is None:
            raise LookupError(
                f"agent config {agent_config_id!r} not found in the agent_configs table "
                "(PUT it to /agent-configs/{config_id} or include agent_configs in POST /runs)"
            )
        return AgentConfig.model_validate(_payload(row))

    def perturbation_resolver(self, perturbation_id: str) -> PerturbationSpec | None:
        return resolve_perturbation(perturbation_id)
