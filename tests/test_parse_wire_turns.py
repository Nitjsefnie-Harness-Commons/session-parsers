"""parse_wire turns and user messages: claudit's turn boundaries, billed turns and typed prompts."""
import os

import _util
import pytest

_PW = _util.load(_util.script("parse_wire.py"))
T, NOTE = 1785000000000, "<task-notification>done</task-notification>"


def _text(text):
    return [{"type": "text", "text": text}]


def _context(text, kind, time):
    msg = {"role": "user", "content": _text(text), "toolCalls": [], "origin": {"kind": kind}}
    return {"type": "context.append_message", "message": msg, "time": time}


def _loop(time, step, **event):
    return {"type": "context.append_loop_event", "event": {"type": "step.begin", "turnId": "0", "step": step, **event}, "time": time}


def _usage(time, fresh, output, read):
    return {"type": "usage.record", "model": "kimi-code/k3", "usageScope": "turn", "time": time,
            "usage": {"inputOther": fresh, "output": output, "inputCacheRead": read, "inputCacheCreation": 0}}


def _kimi_code(steer_origin):
    return [{"type": "metadata", "protocol_version": "1.4", "created_at": T},
            {"type": "turn.prompt", "input": _text("fix the bug"), "origin": {"kind": "user"}, "time": T + 1000},
            _context("fix the bug", "user", T + 1100), _context("<system-reminder>note</system-reminder>", "injection", T + 1200),
            _loop(T + 1300, 1), _loop(T + 5000, 1, type="content.part", part={"type": "text", "text": "looking"}),
            _usage(T + 6000, 1000, 10, 0), {"type": "turn.steer", "input": _text(NOTE), "time": T + 7000} | steer_origin,
            _context(NOTE, "background_task", T + 7100), _loop(T + 7200, 2),
            _loop(T + 9000, 2, type="content.part", part={"type": "text", "text": "done"}), _usage(T + 9500, 50, 5, 1000)]


def _legacy(ts, typ, **payload):
    return {"timestamp": 1782000000 + ts, "message": {"type": typ, "payload": payload}}


TOKENS = {"input_other": 500, "output": 20, "input_cache_read": 0, "input_cache_creation": 0}
LEGACY = [{"type": "metadata", "protocol_version": "1.10"}, _legacy(0, "TurnBegin", user_input="/status"),
          _legacy(0.02, "ContentPart", type="text", text="local reply"), _legacy(0.05, "TurnEnd"),
          _legacy(100, "TurnBegin", user_input="explain"), _legacy(100.5, "StepBegin", n=1),
          _legacy(103, "SteerInput", user_input=_text("briefly")), _legacy(110, "ContentPart", type="text", text="answer"),
          _legacy(111, "StatusUpdate", context_tokens=500, token_usage=TOKENS, message_id="m1"), _legacy(112, "TurnEnd")]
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
    for name in ("a", "b")[:files] if files > 1 else ("",):  # a directory's wires are merged by time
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
