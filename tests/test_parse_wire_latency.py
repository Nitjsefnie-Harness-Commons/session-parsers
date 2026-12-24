"""parse_wire --reply-latency: claudit's windows, per file in line order, on the issue snippets and their edge cases."""
import json
import os
import re

import _util
from _util import WIRE_T as T, WIRE_TOKENS as TOKENS, wire_context, wire_legacy as _legacy, wire_text
import pytest

_PW, KIMI = _util.load(_util.script("parse_wire.py")), _util.wire_kimi_code({"origin": {"kind": "background_task"}})
LEGACY = _util.WIRE_LEGACY[:3] + [_legacy(0.03, "StatusUpdate", context_usage=0.0, token_usage=None)] + _util.WIRE_LEGACY[3:]


def _prompt(text, time, typ="turn.prompt"):
    return {"type": typ, "input": wire_text(text) if text else [], "origin": {"kind": "user"}, "time": T + time}


def _part(time, text, turn_id="0"):
    return _util.wire_loop(T + time, 1, type="content.part", turnId=turn_id, part={"type": "text", "text": text})


def _turn(begin, user_input, *marks):  # marks: (offset, a ContentPart type or "billed"); TurnEnd 1 s after the last
    parts = [_legacy(begin + dt, "StatusUpdate", token_usage=TOKENS) if kind == "billed" else _legacy(begin + dt, "ContentPart", type=kind, think="t", text="t")
             for dt, kind in marks]
    return [_legacy(begin, "TurnBegin", user_input=user_input), *parts, _legacy(begin + marks[-1][0] + 1, "TurnEnd")]


TWO_PROMPTS = [KIMI[0], _prompt("one", 1000), _util.wire_loop(T + 1100, 1), _part(3000, "a"), _util.wire_usage(T + 4000, 100, 5, 0),
               _prompt("two", 10000), _util.wire_loop(T + 10100, 1, turnId="1"), _part(15000, "b", "1"), _util.wire_usage(T + 16000, 50, 5, 100)]
STEERS = [KIMI[0], _prompt("p0", 500), _prompt("p", 1000), _part(1500, "x"), _prompt("p2", 2000), _prompt("s1", 2500, "turn.steer"),
          _prompt("s2", 2600, "turn.steer"), wire_context("s2", "user", T + 3000), _part(4000, "y"), wire_context("s1", "user", T + 5000),
          _prompt("", 5100, "turn.steer"), wire_context("", "injection", T + 5200), _part(7000, "z")]
IMAGE = [{"type": "image_url", "image_url": {"url": "file:///x.png"}}]
UNSTAMPED = {"timestamp": "unparseable", "message": {"type": "ContentPart", "payload": {"type": "text", "text": "x"}}}
GLUED, C = json.dumps(_legacy(302, "TurnEnd")) + json.dumps(_legacy(310, "TurnBegin", user_input="q2")), _turn(200, "c", (3, "text"), (4, "billed"))
LEGACY_EDGES = [LEGACY[0], *_turn(0, "a", (4, "billed"), (6, "text")), *_turn(100, "b", (2, "think"), (5, "text"), (6, "billed")), C[0], UNSTAMPED,
                *C[1:], *_turn(300, "q1", (1, "text"))[:2], GLUED, *_turn(310, "q2", (2, "text"), (3, "billed"))[1:]]  # GLUED: two records, one line


@pytest.mark.parametrize("records, files, rows", [
    (KIMI, 1, [("4.00", "fix the bug"), ("1.90", _util.WIRE_NOTE)]),
    (KIMI[:7] + KIMI[8:], 1, [("4.00", "fix the bug")]),
    (KIMI[:8] + KIMI[9:], 1, [("4.00", "fix the bug")]),
    (STEERS, 1, [("1.00", "s2"), ("0.50", "p")]),
    (LEGACY, 1, [("10.00", "explain")]),
    (LEGACY[:5] + LEGACY[6:], 1, []),
    (LEGACY_EDGES, 1, [("4.00", "a"), ("3.00", "c"), ("2.00", "b"), ("2.00", "q2")]),
    ([KIMI[0], _prompt("one", 1000), _part(3000, "a") | {"time": 0}, _part(4000, "b")], 1, [("3.00", "one")]),
    ([KIMI[0], _prompt("one", 1000), _util.wire_loop(T + 2000, 1, type="content.part", part={"type": "image_url", "image_url": {"url": "u"}}), _part(4000, "b")], 1, [("1.00", "one")]),
    (TWO_PROMPTS, 1, [("5.00", "two"), ("2.00", "one")]),
    (TWO_PROMPTS, 2, [("5.00", "two"), ("5.00", "two"), ("2.00", "one"), ("2.00", "one")]),
    ([KIMI[0], _prompt("look", 1000), wire_context("look", "user", T + 1100), _part(3000, "ok"), _prompt("", 5000, "turn.steer") | {"input": IMAGE}, wire_context(IMAGE, "user", T + 5100), _part(8000, "a png")], 1, [("2.90", ""), ("2.00", "look")]),
], ids=["prompt-and-steer-delivery", "delivery-without-steer", "steer-without-delivery", "replaced-anchors-and-fifo-steers",
        "legacy-billed-turn-only", "legacy-turn-end-clears", "legacy-first-stamped-output", "kimi-first-stamped-output", "kimi-image-part-ends-window", "kimi-turn-end-keeps-window", "directory-of-two", "steer-without-text"])
def test_reply_latency_windows(tmp, records, files, rows):
    for name in ("a", "b") if files == 2 else ("",):  # a directory's wires are merged by time
        os.makedirs(os.path.join(tmp, name), exist_ok=True)
        path = _util.write_jsonl(os.path.join(tmp, name, "wire.jsonl"), records)
    out = _util.run_main(_PW, tmp, [tmp if files > 1 else path, "--reply-latency"])[1]
    assert re.findall(r"L\d+ +([\d.]+)s  (.*)", out) == rows and (f"count: {len(rows)} " in out or not rows), out
    assert "(gap from a prompt or steer's delivery to the first reply output; legacy: TurnBegin to a billed turn's first output)" in out
