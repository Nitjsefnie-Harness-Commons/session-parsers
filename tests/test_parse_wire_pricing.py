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


def _total(report):
    return float(next(ln for ln in report.splitlines() if "TOTAL" in ln).split("$")[1])


def _status(ts, mid):
    msg = {"type": "StatusUpdate", "payload": {"token_usage": USAGE, "message_id": mid}}
    return {"message": msg} if ts is None else {"timestamp": ts, "message": msg}


def _turn(ts):
    return {"timestamp": ts, "message": {"type": "TurnBegin", "payload": {"user_input": "hi"}}}


_META = {"type": "metadata", "protocol_version": "1.10"}
_RECORD = {"type": "usage.record", "model": "kimi-code/kimi-for-coding", "usageScope": "turn", "time": 1782000003000,
           "usage": {"inputOther": 0, "output": 0, "inputCacheRead": 10_000_000, "inputCacheCreation": 0}}


@pytest.mark.parametrize("records, model, cache_read, total", [
    ([_META | {"protocol_version": "1.4", "created_at": 1782000000000}, _RECORD], "kimi-k2-7-code", "0.19", 1.90),
    ([_META, _turn(CUT - 60), _status(CUT - 40, "m1"), _status(CUT + 70, "m2")], "kimi-k2-6", "0.16", 3.50),
    ([_META, _turn(CUT - 60), _status(None, "m1")], "kimi-k2-6", "0.16", 1.60),
], ids=["kimi-code-after-the-cutover", "legacy-either-side-of-the-cutover", "legacy-without-a-timestamp"])
def test_each_record_bills_at_its_own_time_by_the_ladder(tmp, records, model, cache_read, total):
    path = _util.write_jsonl(f"{tmp}/wire.jsonl", records)
    for report in (_util.run_main(_PW, tmp, [path, "--cache"])[1], _PW.compute_cache(_PW.extract_events(path)[1])):  # the latter: no event list, so a stamp comes from the meta events
        assert f"Detected model: {model}" in report and f"cache_read=${cache_read}" in report and _total(report) == total
