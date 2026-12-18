"""parse_wire --cache: each record priced at its own time by claudit's Kimi model ladder."""
from datetime import datetime, timezone

import _util
import pytest

_PW = _util.load(_util.script("parse_wire.py"))
_WP = _util.load(_util.script("_wire_pricing.py"))
CUT, K3 = 1781217035, 1784213155
USAGE = {"input_other": 0, "output": 0, "input_cache_read": 10_000_000, "input_cache_creation": 0}


def _at(epoch):
    return None if epoch is None else datetime.fromtimestamp(epoch, tz=timezone.utc)


@pytest.mark.parametrize("model, epoch, label", [
    ("k3", CUT - 1, "kimi-k3"), ("kimi-code/k3", None, "kimi-k3"),
    ("moonshot/kimi-k3-preview", CUT - 1, "kimi-k3"), ("kimi-k2-7-code", CUT - 1, "kimi-k2-7-code"),
    ("kimi-for-coding", CUT - 1, "kimi-k2-6"), ("kimi-for-coding", CUT, "kimi-k2-7-code"),
    ("kimi-for-coding", K3, "kimi-k2-7-code"), ("kimi-for-coding", None, "kimi-k2-7-code"),
    (None, CUT - 1, "kimi-k2-6"), (None, CUT, "kimi-k2-7-code"), (None, K3 - 1, "kimi-k2-7-code"),
    (None, K3, "kimi-k3"), (None, None, "kimi-k2-7-code")])
def test_the_ladder_picks_the_canonical_model(model, epoch, label):
    assert _WP.canonical_model(model, _at(epoch)) == label


def _cache(tmp, records):
    path = _util.write_jsonl(f"{tmp}/wire.jsonl", records)
    return _util.run_main(_PW, tmp, [path, "--cache"])[1]


def _total(report):
    return float(next(ln for ln in report.splitlines() if "TOTAL" in ln).split("$")[1])


def _status(ts, mid):
    msg = {"type": "StatusUpdate", "payload": {"token_usage": USAGE, "message_id": mid}}
    return {"message": msg} if ts is None else {"timestamp": ts, "message": msg}


def _turn(ts):
    return {"timestamp": ts, "message": {"type": "TurnBegin", "payload": {"user_input": "hi"}}}


def test_a_kimi_code_record_after_the_cutover_bills_k2_7_code(tmp):
    meta = {"type": "metadata", "protocol_version": "1.4", "created_at": 1782000000000}
    usage = {"inputOther": 0, "output": 0, "inputCacheRead": 10_000_000, "inputCacheCreation": 0}
    report = _cache(tmp, [meta, {"type": "usage.record", "model": "kimi-code/kimi-for-coding",
                                 "usage": usage, "usageScope": "turn", "time": 1782000003000}])
    assert "Detected model: kimi-k2-7-code" in report and "cache_read=$0.19" in report
    assert _total(report) == 1.90


def test_legacy_records_on_both_sides_of_the_cutover_each_bill_at_their_own_time(tmp):
    report = _cache(tmp, [{"type": "metadata", "protocol_version": "1.10"}, _turn(CUT - 60),
                          _status(CUT - 40, "m1"), _status(CUT + 70, "m2")])
    assert "Detected model: kimi-k2-6" in report and _total(report) == 3.50


def test_a_record_without_a_timestamp_uses_the_sessions_first_event_time(tmp):
    report = _cache(tmp, [{"type": "metadata", "protocol_version": "1.10"}, _turn(CUT - 60), _status(None, "m1")])
    assert "Detected model: kimi-k2-6" in report and _total(report) == 1.60
