"""Happy path against the real compose Postgres (make dev).

Same seeded-grid assertions as the sqlite suite, through the actual
postgres+asyncpg engine. Marked ``integration``; skips cleanly when the
local stack is down. Every blocking call is bounded.
"""

import socket
import uuid

import httpx
import pytest
import sqlalchemy as sa
from api import create_app
from api_fixtures import seed_run
from orchestrator import TrialStore, init_db
from orchestrator.db import runs as runs_table
from orchestrator.db import trials as trials_table
from sqlalchemy.ext.asyncio import create_async_engine

pytestmark = pytest.mark.integration

PG_URL = "postgresql+asyncpg://eval:eval@localhost:5432/eval"


def _pg_up() -> bool:
    try:
        with socket.create_connection(("localhost", 5432), timeout=2):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _pg_up(), reason="local postgres (make dev) not reachable on :5432")
async def test_happy_path_against_local_postgres():
    engine = create_async_engine(PG_URL, connect_args={"timeout": 10}, pool_timeout=10)
    run_id = f"run-api-it-{uuid.uuid4().hex[:8]}"
    try:
        await init_db(engine)
        store = TrialStore(engine)
        _, msgs = await seed_run(store, run_id=run_id)
        assert len(msgs) == 36

        app = create_app(store=store)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", timeout=60
        ) as client:
            detail = (await client.get(f"/runs/{run_id}")).json()
            assert detail["states"]["scored"] == 36

            body = (await client.get(f"/runs/{run_id}/results?resamples=200&seed=1")).json()
            cell = next(
                c
                for c in body["cells"]
                if c["agent_config_id"] == "cfgA" and c["condition"] == "clean"
            )
            assert cell["eva_a"]["pass@1"] == pytest.approx(5 / 9)
            assert cell["eva_a"]["pass@k"] == pytest.approx(2 / 3)
            assert cell["eva_a"]["pass^k"] == pytest.approx(35 / 81)

            recomputed = await client.post(
                f"/runs/{run_id}/recompute-thresholds",
                json={"overrides": {"faithfulness": 0.3}, "resamples": 0, "persist": False},
            )
            cell = next(
                c
                for c in recomputed.json()["cells"]
                if c["agent_config_id"] == "cfgA" and c["condition"] == "clean"
            )
            assert cell["eva_a"]["pass@1"] == pytest.approx(8 / 9)

            deltas = (
                await client.get(f"/runs/{run_id}/results/deltas?permutations=500&seed=2")
            ).json()
            assert deltas["cells"]["cfgA:eva_a:noise"]["mean_delta"] == pytest.approx(-5 / 9)
    finally:
        async with engine.begin() as conn:
            await conn.execute(sa.delete(trials_table).where(trials_table.c.run_id == run_id))
            await conn.execute(sa.delete(runs_table).where(runs_table.c.run_id == run_id))
        await engine.dispose()
