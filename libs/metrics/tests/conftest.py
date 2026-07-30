from pathlib import Path

import pytest
from eval_metrics import Trace, build_trace, load_audit_events, load_bus_events

FIXTURES = Path(__file__).parent / "fixtures"


def trace_from_fixture(name: str) -> Trace:
    bus = load_bus_events(FIXTURES / f"{name}_bus.jsonl")
    audit = load_audit_events(FIXTURES / f"{name}_audit.jsonl")
    return build_trace(bus, audit)


@pytest.fixture
def conv_trace() -> Trace:
    return trace_from_fixture("conv")


SYNTHETIC_DIR = FIXTURES / "synthetic_overlap"
LIVE_DIR = FIXTURES / "live_trial"


def trace_from_dir(directory: Path) -> Trace:
    bus = load_bus_events(directory / "bus_events.jsonl")
    audit = load_audit_events(directory / "audit_log.jsonl")
    return build_trace(bus, audit)


@pytest.fixture
def synthetic_trace() -> Trace:
    return trace_from_dir(SYNTHETIC_DIR)


@pytest.fixture
def live_trace() -> Trace:
    return trace_from_dir(LIVE_DIR)
