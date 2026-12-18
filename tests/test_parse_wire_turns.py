"""parse_wire turns and user messages: claudit's turn boundaries, billed turns and typed prompts."""
import os

import _util
from _util import WIRE_LEGACY as LEGACY, WIRE_TOKENS as TOKENS, wire_kimi_code as _kimi_code, wire_legacy as _legacy
import pytest

_PW = _util.load(_util.script("parse_wire.py"))
KIMI_ROWS, LEGACY_ROWS = [("unbilled", "0"), ("1", "1,000"), ("2", "1,050")], [("unbilled", "0"), ("1", "500")]
KIMI_TOTAL, LEGACY_TOTAL = "Total: 2 turns (3 incl. unbilled)", "Total: 1 turns (2 incl. unbilled)"


@pytest.mark.parametrize("records, files, rows, total, users", [
    (_kimi_code({"origin": {"kind": "background_task"}}), 1, KIMI_ROWS, KIMI_TOTAL, 1),
    (_kimi_code({"origin": {"kind": "user"}}), 1, KIMI_ROWS, KIMI_TOTAL, 2),
    (_kimi_code({}), 1, KIMI_ROWS, KIMI_TOTAL, 2),
    (_kimi_code({}), 2, [*KIMI_ROWS, ("unbilled", "0"), ("3", "1,000"), ("4", "1,050")], "Total: 4 turns (6 incl. unbilled)", 4),
    (LEGACY, 1, LEGACY_ROWS, LEGACY_TOTAL, 2),
    (LEGACY[:-1] + [_legacy(111.5, "StatusUpdate", context_tokens=500), LEGACY[-1]], 1, LEGACY_ROWS, LEGACY_TOTAL, 2),
    (LEGACY[:-1] + [_legacy(111.5, "StatusUpdate", context_tokens=500, token_usage={}), LEGACY[-1]], 1, LEGACY_ROWS, LEGACY_TOTAL, 2),
    (LEGACY[:-2] + [_legacy(110.5, "StatusUpdate", token_usage=TOKENS),
                    _legacy(111, "StatusUpdate", token_usage=TOKENS | {"input_other": 0}), LEGACY[-1]], 1,
     [("unbilled", "0")] * 2, "Total: 0 turns (2 incl. unbilled)", 2),
    (LEGACY[:3] + LEGACY[4:], 1, [("unbilled", "(open)", "---", "0"), ("1", "500")], LEGACY_TOTAL, 2),
], ids=["background-steer", "user-steer", "steer-without-origin", "directory-of-two", "legacy", "legacy-status-without-usage",
        "legacy-empty-usage", "zero-input-unbilled", "turn-begin-without-turn-end"])
def test_turns_and_user_messages(tmp, records, files, rows, total, users):
    for name in ("a", "b") if files == 2 else ("",):  # a directory's wires are merged by time
        os.makedirs(os.path.join(tmp, name), exist_ok=True)
        path = _util.write_jsonl(os.path.join(tmp, name, "wire.jsonl"), records)
    turns, stats = (_util.run_main(_PW, tmp, [tmp if files > 1 else path, mode])[1] for mode in ("--turns", "--stats"))
    body = [ln.split() for ln in turns.splitlines()[3:-2]]
    # An open turn's row is also checked for its end columns, `(open)` and `---`.
    assert [(r[0], r[-2]) if r[-4] != "---" else (r[0], r[4], r[-4], r[-2]) for r in body] == rows and total in turns, turns
    counted = sum(row[0] != "unbilled" for row in rows)
    assert f"User msgs:  {users}\n" in stats and f"Turns:      {counted}\n" in stats, stats


def test_echoes_stay_user_messages_marked_as_deliveries(tmp):
    events, _meta = _PW.extract_events(_util.write_jsonl(f"{tmp}/wire.jsonl", _kimi_code({"origin": {"kind": "background_task"}})))
    assert [(e["type"], e["origin"], e.get("delivery", False)) for e in events if "origin" in e] == [
        ("user_message", "user", False), ("user_message", "user", True), ("user_message", "injection", True),
        ("steer_input", "background_task", False), ("user_message", "background_task", True)]


_LEGACY_SPAN = ["Start:      2026-06-21 00:00:00 UTC  (event span)", "End:        2026-06-21 00:01:50 UTC  (event span)", "Duration:   1m 50s  (wall, event span)"]
_REQUEST = [_legacy(120, "StatusUpdate", token_usage=TOKENS), _legacy(105, "StatusUpdate", token_usage=TOKENS)]  # a request span is earliest to latest, not first to last in the file


@pytest.mark.parametrize("records, span", [
    (_kimi_code({}), ["Start:      2026-07-25 17:20:01 UTC  (event span)", "End:        2026-07-25 17:20:09 UTC  (event span)", "Duration:   0m 8s  (wall, event span)", "Req span:   0m 4s  (wall, request span)"]),
    (LEGACY, [*_LEGACY_SPAN, "Req span:   0m 0s  (wall, request span)"]),
    (LEGACY[:9] + _REQUEST + LEGACY[9:], [*_LEGACY_SPAN, "Req span:   0m 15s  (wall, request span)"]),
    (LEGACY[:8] + LEGACY[9:], _LEGACY_SPAN),
], ids=["kimi-code-gap-rounds-up", "legacy-single-request", "earliest-to-latest-request", "no-billed-request"])
def test_stats_reports_the_request_span_beside_the_event_span(tmp, records, span):
    stats = _util.run_main(_PW, tmp, [_util.write_jsonl(f"{tmp}/wire.jsonl", records), "--stats"])[1]
    assert [ln for ln in stats.splitlines() if ln.startswith(("Start:", "End:", "Duration:", "Req span:"))] == span, stats


def test_a_timezone_less_iso_stamp_among_epoch_stamps_works_in_stats_and_cache(tmp):
    path = _util.write_jsonl(f"{tmp}/wire.jsonl", LEGACY[:9] + [_legacy(0, "StatusUpdate", token_usage=TOKENS) | {"timestamp": "2026-06-21T00:02:11"}] + LEGACY[9:])
    assert "Req span:   0m 20s  (wall, request span)" in _util.run_main(_PW, tmp, [path, "--stats"])[1]
    assert "Detected model: kimi-k2-7-code" in _util.run_main(_PW, tmp, [path, "--cache"])[1]
