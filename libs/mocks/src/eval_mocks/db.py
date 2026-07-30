"""Per-trial scenario database with rollback journal and canonical hashing.

Shape: ``{collection_name: {record_id: {field: value}}}``.

Every mutation goes through the rollback journal: an inverse operation is
recorded, tagged with the acting ``tool_call_id``, so that
``rollback(tool_call_id)`` (driven by ``tool_call_cancellation`` from the Live
API, spec §16 item 5) undoes exactly that call's writes in reverse order.

Canonicalization rules (spec §9.1):

- dict keys sorted recursively;
- floats that are integral become ints (``2.0`` == ``2``);
- strings are stripped of trailing whitespace;
- fields matching ``ignore_fields`` dotted paths (``*`` matches one path
  segment, e.g. ``bookings.*.updated_at``) are excluded from hashing/diffing.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from eval_schemas.scenario import Scenario

    from .executor import MockToolExecutor

_MISSING = object()

DiffKind = Literal["added", "removed", "changed"]


@dataclass(frozen=True)
class Diff:
    """One human-readable field-level difference (actual vs ground truth)."""

    kind: DiffKind
    path: str
    expected: Any  # value in the ground truth ("removed"/"changed"); None for "added"
    actual: Any  # value in the trial DB ("added"/"changed"); None for "removed"

    def __str__(self) -> str:
        if self.kind == "added":
            return f"+ {self.path} = {self.actual!r} (not in ground truth)"
        if self.kind == "removed":
            return f"- {self.path} = {self.expected!r} (missing from final state)"
        return f"~ {self.path}: expected {self.expected!r}, got {self.actual!r}"


def _parse_patterns(ignore_fields: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(p.split(".")) for p in ignore_fields)


def _is_ignored(path: tuple[str, ...], patterns: tuple[tuple[str, ...], ...]) -> bool:
    for pat in patterns:
        if len(pat) == len(path) and all(p in ("*", seg) for p, seg in zip(pat, path, strict=True)):
            return True
    return False


def canonicalize(
    value: Any,
    ignore_fields: Iterable[str] = (),
    _path: tuple[str, ...] = (),
    _patterns: tuple[tuple[str, ...], ...] | None = None,
) -> Any:
    """Return the canonical form of ``value`` (see module docstring)."""
    patterns = _parse_patterns(ignore_fields) if _patterns is None else _patterns
    if isinstance(value, dict):
        return {
            str(k): canonicalize(v, _path=(*_path, str(k)), _patterns=patterns)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if not _is_ignored((*_path, str(k)), patterns)
        }
    if isinstance(value, list):
        return [
            canonicalize(v, _path=(*_path, str(i)), _patterns=patterns) for i, v in enumerate(value)
        ]
    if isinstance(value, bool):  # bool before int/float: bool is an int subclass
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        return value.rstrip()
    return value


def canonical_json(value: Any, ignore_fields: Iterable[str] = ()) -> str:
    return json.dumps(canonicalize(value, ignore_fields), sort_keys=True, separators=(",", ":"))


def canonical_hash_of(value: Any, ignore_fields: Iterable[str] = ()) -> str:
    """SHA-256 hex digest of the canonicalized JSON form of ``value``."""
    return hashlib.sha256(canonical_json(value, ignore_fields).encode("utf-8")).hexdigest()


def _diff_recursive(actual: Any, expected: Any, path: tuple[str, ...], out: list[Diff]) -> None:
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in sorted(set(actual) | set(expected)):
            sub = (*path, str(key))
            if key not in expected:
                out.append(Diff("added", ".".join(sub), None, actual[key]))
            elif key not in actual:
                out.append(Diff("removed", ".".join(sub), expected[key], None))
            else:
                _diff_recursive(actual[key], expected[key], sub, out)
        return
    if actual != expected:
        out.append(Diff("changed", ".".join(path) or "$", expected, actual))


class ScenarioDB:
    """Mutable per-trial clone of a scenario's ``initial_db``.

    All writes go through the rollback journal. Read helpers return deep
    copies so callers cannot mutate state behind the journal's back.
    """

    def __init__(self, source: Scenario | dict[str, Any], ignore_fields: Iterable[str] = ()):
        initial = source if isinstance(source, dict) else source.initial_db
        self._data: dict[str, Any] = copy.deepcopy(initial)
        self.ignore_fields: frozenset[str] = frozenset(ignore_fields)
        self._journal: list[tuple[str, Callable[[], None]]] = []
        #: tool_call_id used when write ops are called without an explicit one;
        #: set by MockToolExecutor around each tool fn invocation.
        self.current_tool_call_id: str | None = None
        #: back-reference set by MockToolExecutor so auth tool fns can call
        #: ``db.executor.set_auth_level(n)``.
        self.executor: MockToolExecutor | None = None

    # -- reads ---------------------------------------------------------------

    @property
    def data(self) -> dict[str, Any]:
        """Deep copy of the full current state."""
        return copy.deepcopy(self._data)

    def get(self, collection: str, record_id: str) -> dict[str, Any] | None:
        rec = self._data.get(collection, {}).get(record_id)
        return copy.deepcopy(rec) if rec is not None else None

    def query(self, collection: str, **equals: Any) -> dict[str, dict[str, Any]]:
        """Records in ``collection`` whose fields equal all given values."""
        return {
            rid: copy.deepcopy(rec)
            for rid, rec in self._data.get(collection, {}).items()
            if all(rec.get(f) == v for f, v in equals.items())
        }

    # -- writes (journaled) ----------------------------------------------------

    def _tcid(self, tool_call_id: str | None) -> str:
        tcid = tool_call_id if tool_call_id is not None else self.current_tool_call_id
        if tcid is None:
            raise ValueError("write requires a tool_call_id (none active on this db)")
        return tcid

    def set_field(
        self,
        collection: str,
        record_id: str,
        field: str,
        value: Any,
        *,
        tool_call_id: str | None = None,
    ) -> None:
        tcid = self._tcid(tool_call_id)
        rec = self._data[collection][record_id]  # KeyError if missing: caller's bug
        old = copy.deepcopy(rec[field]) if field in rec else _MISSING

        def undo() -> None:
            if old is _MISSING:
                rec.pop(field, None)
            else:
                rec[field] = old

        rec[field] = copy.deepcopy(value)
        self._journal.append((tcid, undo))

    def insert(
        self,
        collection: str,
        record_id: str,
        record: dict[str, Any],
        *,
        tool_call_id: str | None = None,
    ) -> None:
        tcid = self._tcid(tool_call_id)
        coll = self._data.setdefault(collection, {})
        if record_id in coll:
            raise KeyError(f"{collection}/{record_id} already exists")

        def undo() -> None:
            coll.pop(record_id, None)

        coll[record_id] = copy.deepcopy(record)
        self._journal.append((tcid, undo))

    def delete(self, collection: str, record_id: str, *, tool_call_id: str | None = None) -> None:
        tcid = self._tcid(tool_call_id)
        coll = self._data[collection]
        old = coll.pop(record_id)  # KeyError if missing

        def undo() -> None:
            coll[record_id] = old

        self._journal.append((tcid, undo))

    # -- rollback ---------------------------------------------------------------

    def rollback(self, tool_call_id: str) -> int:
        """Undo every mutation made by ``tool_call_id``, newest first.

        Returns the number of mutations undone.
        """
        undone = 0
        kept: list[tuple[str, Callable[[], None]]] = []
        for tcid, undo in reversed(self._journal):
            if tcid == tool_call_id:
                undo()
                undone += 1
            else:
                kept.append((tcid, undo))
        kept.reverse()
        self._journal = kept
        return undone

    # -- hashing / diff -----------------------------------------------------------

    def canonical_hash(self) -> str:
        return canonical_hash_of(self._data, self.ignore_fields)

    def hash_of(self, data: dict[str, Any]) -> str:
        """Hash arbitrary data through this DB's canonicalizer/ignore rules."""
        return canonical_hash_of(data, self.ignore_fields)

    def diff(self, ground_truth: dict[str, Any]) -> list[Diff]:
        """Field-level differences between current state and ground truth."""
        actual = canonicalize(self._data, self.ignore_fields)
        expected = canonicalize(ground_truth, self.ignore_fields)
        out: list[Diff] = []
        _diff_recursive(actual, expected, (), out)
        return out
