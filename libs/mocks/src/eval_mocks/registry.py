"""Toolset registry: scenario domain -> deterministic mock toolset.

Dispatch is by ``scenario.domain``: exact match first, then the longest
registered key that is a prefix of the domain (so ``zomato-rider-support``
resolves to the ``zomato`` toolset). Unknown domains raise a
:class:`LookupError` listing the known domains — a queued trial for an
unregistered use case should fail loudly, not run against the wrong mocks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .airline import AIRLINE_IGNORE_FIELDS, airline_toolset
from .executor import MockTool
from .insurance import INSURANCE_IGNORE_FIELDS, insurance_toolset
from .zomato import ZOMATO_IGNORE_FIELDS, zomato_toolset

__all__ = ["ignore_fields_for", "known_domains", "register_toolset", "toolset_for"]

#: domain key -> (toolset factory, hashing ignore-field patterns)
_REGISTRY: dict[str, tuple[Callable[[], list[MockTool]], frozenset[str]]] = {
    "airline": (airline_toolset, AIRLINE_IGNORE_FIELDS),
    "zomato": (zomato_toolset, ZOMATO_IGNORE_FIELDS),
    "insurance": (insurance_toolset, INSURANCE_IGNORE_FIELDS),
    "allied-insurance": (insurance_toolset, INSURANCE_IGNORE_FIELDS),
}


def register_toolset(
    domain: str,
    factory: Callable[[], list[MockTool]],
    ignore_fields: frozenset[str] = frozenset(),
) -> None:
    """Register (or replace) a toolset for a domain key."""
    _REGISTRY[domain] = (factory, frozenset(ignore_fields))


def known_domains() -> list[str]:
    return sorted(_REGISTRY)


def _domain_of(scenario: Any) -> str:
    domain = scenario.get("domain") if isinstance(scenario, dict) else scenario.domain
    return str(domain or "")


def _lookup(domain: str) -> tuple[Callable[[], list[MockTool]], frozenset[str]]:
    entry = _REGISTRY.get(domain)
    if entry is not None:
        return entry
    # Longest registered key that prefixes the domain (e.g. "zomato" for
    # "zomato-rider-support").
    for key in sorted(_REGISTRY, key=len, reverse=True):
        if domain.startswith(key):
            return _REGISTRY[key]
    raise LookupError(
        f"no mock toolset registered for scenario domain {domain!r}; "
        f"known domains: {', '.join(known_domains())}"
    )


def toolset_for(scenario: Any) -> list[MockTool]:
    """Resolve the scenario's mock toolset (fresh MockTool list per call)."""
    factory, _ = _lookup(_domain_of(scenario))
    return factory()


def ignore_fields_for(scenario: Any) -> frozenset[str]:
    """Hashing ignore-field patterns for the scenario's domain."""
    _, ignore = _lookup(_domain_of(scenario))
    return ignore
