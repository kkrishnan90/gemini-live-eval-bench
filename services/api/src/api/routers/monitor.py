"""/monitor/{run_id}: WebSocket stream of trial state-change events.

Local mode POLLS the trials table every ``poll_interval`` seconds (default
2 s, per §14 live-monitor freshness) and emits one ``state`` event per
observed change, plus a ``heartbeat`` each cycle so clients can detect a
stalled stream. Production upgrade path (Phase 12/13): a Pub/Sub push
subscription on trial state-change events fans into this same socket,
replacing the poll loop — the wire protocol below stays identical.

Wire protocol (JSON messages, server → client):
    {"type": "snapshot", "run_id", "states": {trial_id: state}}   on connect
    {"type": "state", "trial_id", "state", "previous"}            on change
    {"type": "heartbeat", "run_id", "trials": n}                  each cycle
Client → server: the text ``"close"`` requests a clean 1000 close.
"""

from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["monitor"])


@router.websocket("/monitor/{run_id}")
async def monitor(ws: WebSocket, run_id: str) -> None:
    await ws.accept()
    api_store = ws.app.state.api_store
    poll_interval: float = ws.app.state.poll_interval

    stop = asyncio.Event()

    async def receiver() -> None:
        try:
            while True:
                msg = await ws.receive_text()
                if msg == "close":
                    stop.set()
                    return
        except WebSocketDisconnect:
            stop.set()

    recv_task = asyncio.create_task(receiver())
    try:
        known = await api_store.trial_states(run_id)
        await ws.send_json({"type": "snapshot", "run_id": run_id, "states": known})
        while not stop.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=poll_interval)
            if stop.is_set():
                break
            current = await api_store.trial_states(run_id)
            for trial_id, state in current.items():
                previous = known.get(trial_id)
                if state != previous:
                    await ws.send_json(
                        {
                            "type": "state",
                            "trial_id": trial_id,
                            "state": state,
                            "previous": previous,
                        }
                    )
            known = current
            await ws.send_json({"type": "heartbeat", "run_id": run_id, "trials": len(current)})
        with contextlib.suppress(RuntimeError):
            await ws.close(code=1000)  # clean close
    except WebSocketDisconnect:
        pass
    finally:
        recv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await recv_task
