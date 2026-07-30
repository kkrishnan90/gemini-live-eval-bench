"""Governor: the cap actually limits concurrency; headroom gauges track it."""

from __future__ import annotations

import asyncio

import pytest
from orchestrator import Governor, governor_from_env


async def test_cap_limits_concurrency():
    governor = Governor({"live_sessions": 3})
    current = 0
    observed_max = 0

    async def fake_trial(i: int) -> None:
        nonlocal current, observed_max
        async with governor.slot("live_sessions"):
            current += 1
            observed_max = max(observed_max, current)
            await asyncio.sleep(0.01)
            current -= 1

    await asyncio.gather(*(fake_trial(i) for i in range(20)))
    assert observed_max == 3
    assert governor.headroom()["live_sessions"]["in_use"] == 0


async def test_headroom_gauges():
    governor = Governor({"live_sessions": 2, "tts_qps": 4})
    async with governor.slot("live_sessions"):
        gauges = governor.headroom()
        assert gauges["live_sessions"] == {
            "capacity": 2,
            "in_use": 1,
            "free": 1,
            "utilization": 0.5,
        }
        assert gauges["tts_qps"]["free"] == 4
    assert governor.headroom()["live_sessions"]["free"] == 2


async def test_slot_released_on_exception():
    governor = Governor({"live_sessions": 1})
    with pytest.raises(RuntimeError):
        async with governor.slot("live_sessions"):
            raise RuntimeError("boom")
    assert governor.headroom()["live_sessions"]["free"] == 1


def test_governor_from_env_defaults_and_overrides():
    g = governor_from_env({})
    assert g.pools["live_sessions"] == 3  # CPU-safe in-process default
    g = governor_from_env({"GOVERNOR_LIVE_CAP": "2", "GOVERNOR_TTS_QPS": "1"})
    assert g.pools == {"live_sessions": 2, "gemini_qpm": 60, "tts_qps": 1}


async def test_unknown_pool_and_bad_cap():
    governor = Governor({"live_sessions": 1})
    with pytest.raises(KeyError):
        async with governor.slot("nope"):
            pass
    with pytest.raises(ValueError):
        Governor({"live_sessions": 0})
