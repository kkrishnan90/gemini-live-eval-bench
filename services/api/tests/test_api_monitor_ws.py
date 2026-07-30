"""/monitor/{run_id} WebSocket: snapshot, state-change events, heartbeat,
clean close.

Runs under starlette's sync TestClient (its portal owns the event loop), so
the store uses NullPool — no aiosqlite connection crosses loops — and the
mid-stream state change is applied with stdlib sqlite3 directly against the
db file (the monitor only reads states; the §5.2 machine is not under test
here).
"""

import asyncio
import sqlite3

import pytest
from api import create_app
from eval_schemas import Run
from fastapi.testclient import TestClient
from orchestrator import TrialStore, init_db, plan_trials
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool
from starlette.websockets import WebSocketDisconnect

RUN_ID = "run-ws"


def _seed(db_path) -> list[str]:
    async def inner() -> list[str]:
        engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
        await init_db(engine)
        run = Run(run_id=RUN_ID, agent_config_ids=["cfgA"], scenario_set=["s1", "s2"], k_clean=1)
        msgs = plan_trials(run)
        await TrialStore(engine).create_run(run, msgs)
        await engine.dispose()
        return [m["trial_id"] for m in msgs]

    return asyncio.run(inner())


def test_monitor_streams_state_changes_and_closes_cleanly(tmp_path):
    db_path = tmp_path / "ws.db"
    trial_ids = _seed(db_path)
    store = TrialStore.from_url(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    app = create_app(store=store, poll_interval=0.05)

    with TestClient(app) as tc, tc.websocket_connect(f"/monitor/{RUN_ID}") as ws:
        snapshot = ws.receive_json()
        assert snapshot["type"] == "snapshot"
        assert snapshot["states"] == {tid: "queued" for tid in trial_ids}

        # flip one trial's state mid-stream
        con = sqlite3.connect(db_path)
        con.execute("UPDATE trials SET state='running' WHERE trial_id=?", (trial_ids[0],))
        con.commit()
        con.close()

        # each poll cycle sends state changes first, then one heartbeat —
        # read until we've seen the state event AND a heartbeat
        state_event = None
        saw_heartbeat = False
        for _ in range(100):
            msg = ws.receive_json()
            if msg["type"] == "heartbeat":
                saw_heartbeat = True
                assert msg["trials"] == 2
            elif msg["type"] == "state":
                state_event = msg
            if state_event is not None and saw_heartbeat:
                break
        assert state_event == {
            "type": "state",
            "trial_id": trial_ids[0],
            "state": "running",
            "previous": "queued",
        }
        assert saw_heartbeat

        # client-requested clean close (code 1000)
        ws.send_text("close")
        with pytest.raises(WebSocketDisconnect) as excinfo:
            for _ in range(100):
                ws.receive_json()
        assert excinfo.value.code == 1000
