"""parse_wire --reply-latency: claudit's windows, per file in line order, on the turns suite's issue snippets."""
import os
import re

import _util
import pytest
import test_parse_wire_turns as turns

# pylint: disable=protected-access

_PW, T, KIMI = turns._PW, turns.T, turns._kimi_code({"origin": {"kind": "background_task"}})
LEGACY = turns.LEGACY[:3] + [turns._legacy(0.03, "StatusUpdate", context_usage=0.0, token_usage=None)] + turns.LEGACY[3:]


def _prompt(text, time):
    return {"type": "turn.prompt", "input": turns._text(text), "origin": {"kind": "user"}, "time": T + time}


def _part(time, turn_id, text):
    return turns._loop(T + time, 1, type="content.part", turnId=turn_id, part={"type": "text", "text": text})


TWO_PROMPTS = [KIMI[0], _prompt("one", 1000), turns._loop(T + 1100, 1), _part(3000, "0", "a"), turns._usage(T + 4000, 100, 5, 0),
               _prompt("two", 10000), turns._loop(T + 10100, 1, turnId="1"), _part(15000, "1", "b"), turns._usage(T + 16000, 50, 5, 100)]


@pytest.mark.parametrize("records, files, rows", [
    (KIMI, 1, [("4.00", "fix the bug"), ("1.90", turns.NOTE)]),
    (KIMI[:7] + KIMI[8:], 1, [("4.00", "fix the bug")]),
    (KIMI[:8] + KIMI[9:], 1, [("4.00", "fix the bug")]),
    (LEGACY, 1, [("10.00", "explain")]),
    (LEGACY[:5] + LEGACY[6:], 1, []),
    (TWO_PROMPTS, 1, [("5.00", "two"), ("2.00", "one")]),
    (TWO_PROMPTS, 2, [("5.00", "two"), ("5.00", "two"), ("2.00", "one"), ("2.00", "one")]),
], ids=["prompt-and-steer-delivery", "delivery-without-steer", "steer-without-delivery", "legacy-billed-turn-only", "legacy-turn-end-clears",
        "kimi-turn-end-keeps-window", "directory-of-two"])
def test_reply_latency_windows(tmp, records, files, rows):
    for name in ("a", "b")[:files] if files > 1 else ("",):  # a directory's wires are merged by time
        os.makedirs(os.path.join(tmp, name), exist_ok=True)
        path = _util.write_jsonl(os.path.join(tmp, name, "wire.jsonl"), records)
    out = _util.run_main(_PW, tmp, [tmp if files > 1 else path, "--reply-latency"])[1]
    assert re.findall(r"L\d+ +([\d.]+)s  (.*)", out) == rows and (f"count: {len(rows)} " in out or not rows), out
