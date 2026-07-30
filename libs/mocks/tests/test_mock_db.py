"""ScenarioDB: journal rollback, canonical hashing, diffs."""

from eval_mocks.db import Diff, ScenarioDB, canonical_hash_of, canonicalize


def _db(data, ignore=()):
    return ScenarioDB(data, ignore_fields=ignore)


class TestJournalRollback:
    def test_multi_op_rollback_reverse_order(self):
        db = _db({"bookings": {"B1": {"status": "confirmed", "flight_id": "FL1"}}})
        before = db.canonical_hash()
        # One tool call performing several mutations, including on the same field.
        db.set_field("bookings", "B1", "status", "pending", tool_call_id="c1")
        db.set_field("bookings", "B1", "status", "rebooked", tool_call_id="c1")
        db.set_field("bookings", "B1", "flight_id", "FL2", tool_call_id="c1")
        db.insert("bookings", "B2", {"status": "new"}, tool_call_id="c1")
        assert db.rollback("c1") == 4
        assert db.data == {"bookings": {"B1": {"status": "confirmed", "flight_id": "FL1"}}}
        assert db.canonical_hash() == before

    def test_rollback_only_targets_one_call(self):
        db = _db({"c": {"r": {"a": 1}}})
        db.set_field("c", "r", "a", 2, tool_call_id="call-1")
        db.set_field("c", "r", "b", 9, tool_call_id="call-2")
        db.rollback("call-2")
        assert db.get("c", "r") == {"a": 2}

    def test_rollback_restores_deleted_record_and_new_field(self):
        db = _db({"c": {"r": {"a": 1}}})
        db.set_field("c", "r", "new_field", "x", tool_call_id="c1")
        db.delete("c", "r", tool_call_id="c2")
        db.rollback("c2")
        assert db.get("c", "r") == {"a": 1, "new_field": "x"}
        db.rollback("c1")
        assert db.get("c", "r") == {"a": 1}

    def test_rollback_unknown_call_is_noop(self):
        db = _db({"c": {"r": {"a": 1}}})
        assert db.rollback("nope") == 0
        assert db.get("c", "r") == {"a": 1}

    def test_write_without_tool_call_id_raises(self):
        db = _db({"c": {"r": {"a": 1}}})
        try:
            db.set_field("c", "r", "a", 2)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError without an active tool_call_id")


class TestCanonicalHash:
    def test_stable_under_key_order(self):
        a = {"z": {"r1": {"x": 1, "y": 2}}, "a": {"r2": {"k": "v"}}}
        b = {"a": {"r2": {"k": "v"}}, "z": {"r1": {"y": 2, "x": 1}}}
        assert canonical_hash_of(a) == canonical_hash_of(b)

    def test_integral_float_equals_int(self):
        assert canonical_hash_of({"c": {"r": {"n": 2.0}}}) == canonical_hash_of(
            {"c": {"r": {"n": 2}}}
        )
        assert canonical_hash_of({"n": 2.5}) != canonical_hash_of({"n": 2})

    def test_trailing_whitespace_stripped(self):
        assert canonical_hash_of({"s": "MEL  "}) == canonical_hash_of({"s": "MEL"})
        assert canonical_hash_of({"s": " MEL"}) != canonical_hash_of({"s": "MEL"})

    def test_bool_not_confused_with_int(self):
        assert canonical_hash_of({"v": True}) != canonical_hash_of({"v": 1})

    def test_ignored_fields_excluded(self):
        ignore = {"bookings.*.updated_at"}
        a = {"bookings": {"B1": {"status": "ok", "updated_at": "2026-01-01"}}}
        b = {"bookings": {"B1": {"status": "ok", "updated_at": "2030-12-31"}}}
        c = {"bookings": {"B1": {"status": "ok"}}}
        assert canonical_hash_of(a, ignore) == canonical_hash_of(b, ignore)
        assert canonical_hash_of(a, ignore) == canonical_hash_of(c, ignore)
        # Without ignore rules they differ.
        assert canonical_hash_of(a) != canonical_hash_of(b)

    def test_wildcard_matches_single_segment_only(self):
        ignore = {"bookings.*.updated_at"}
        other = {"flights": {"F1": {"updated_at": "x"}}}
        assert canonical_hash_of(other, ignore) != canonical_hash_of(
            {"flights": {"F1": {}}}, ignore
        )

    def test_canonicalize_recurses_into_lists(self):
        assert canonicalize({"a": [2.0, "x ", {"b": 1}]}) == {"a": [2, "x", {"b": 1}]}


class TestDiff:
    def test_changed_added_removed(self):
        db = _db({"bookings": {"B1": {"status": "confirmed", "extra": 1}}})
        gt = {"bookings": {"B1": {"status": "rebooked", "confirmation_sent": True}}}
        diffs = {(d.kind, d.path): d for d in db.diff(gt)}
        changed = diffs[("changed", "bookings.B1.status")]
        assert changed.expected == "rebooked" and changed.actual == "confirmed"
        added = diffs[("added", "bookings.B1.extra")]
        assert added.actual == 1
        removed = diffs[("removed", "bookings.B1.confirmation_sent")]
        assert removed.expected is True
        assert len(diffs) == 3

    def test_diff_respects_ignore_fields(self):
        db = _db(
            {"bookings": {"B1": {"status": "ok", "updated_at": "now"}}},
            ignore={"bookings.*.updated_at"},
        )
        assert db.diff({"bookings": {"B1": {"status": "ok"}}}) == []

    def test_diff_str_is_human_readable(self):
        d = Diff("changed", "bookings.B1.flight_id", "FL200", "FL100")
        assert "bookings.B1.flight_id" in str(d)
        assert "FL200" in str(d) and "FL100" in str(d)

    def test_empty_diff_on_match(self):
        db = _db({"c": {"r": {"n": 2.0, "s": "x "}}})
        assert db.diff({"c": {"r": {"n": 2, "s": "x"}}}) == []
