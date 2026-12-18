"""parse_wire --edits: claudit's line count, kimi-code Edit calls and errored edits."""
import json

import _util
import pytest

_PW = _util.load(_util.script("parse_wire.py"))


def _legacy(edits, is_error=False, name="StrReplaceFile"):
    args = json.dumps({"path": "/w/a.py", "edit": edits})
    call = {"type": "function", "id": "tc1", "function": {"name": name, "arguments": args}}
    result = {"tool_call_id": "tc1", "return_value": {"is_error": is_error, "output": "", "message": "m", "display": []}}
    return [{"type": "metadata", "protocol_version": "1.10"},
            {"timestamp": 1782000000.0, "message": {"type": "TurnBegin", "payload": {"user_input": "go"}}},
            {"timestamp": 1782000001.0, "message": {"type": "ToolCall", "payload": call}},
            {"timestamp": 1782000002.0, "message": {"type": "ToolResult", "payload": result}}]


def _kimi_code(args, is_error=False):
    call = {"type": "tool.call", "toolCallId": "tc1", "name": "Edit", "args": args}
    return [{"type": "metadata", "protocol_version": "1.4", "created_at": 1785000000000},
            {"type": "turn.prompt", "input": _util.wire_text("go"), "origin": {"kind": "user"}, "time": 1785000001000},
            _util.wire_loop(1785000002000, 1, **call),
            _util.wire_loop(1785000002100, 1, type="tool.result", toolCallId="tc1", result={"output": "ok", "isError": is_error})]


def _row(edits, added, removed):
    return f"  {edits:>5}  {added:>7}  {removed:>7}  /w/a.py"


ONE = {"old": "a\nb\n", "new": "a\nc\n"}
KIMI = {"path": "/w/a.py", "old_string": "x = 1\ny = 2\n", "new_string": "x = 1\ny = 3\nz = 4\n"}


@pytest.mark.parametrize("records, present, absent, errors", [
    (_legacy(ONE), [_row(1, 2, 2), "TOTAL: 1 edits across 1 files"], [], 0),
    (_legacy({"old": "a\nb\n", "new": "a\nc"}), [_row(1, 2, 2)], [], 0),
    (_legacy({"old": "", "new": "a\n"}), [_row(1, 1, 0)], [], 0),
    (_legacy({"old": "a", "new": ""}), [_row(1, 0, 1)], [], 0),
    (_kimi_code(KIMI), ["L3    [2026-07-25 17:20:02] /w/a.py\n", "  - 'x = 1\\ny = 2\\n'", _row(1, 3, 2)], ["(no edits"], 0),
    (_kimi_code({"path": "/w/a.py", "new_string": "n"}), ["  - ''\n", _row(1, 1, 0)], [], 0),
    (_kimi_code({"path": "/w/a.py", "old_string": "o\np"}), ["  + ''\n", _row(1, 0, 2)], [], 0),
    (_kimi_code(KIMI | {"edit": ONE}), [_row(1, 2, 2)], [], 0),
    (_kimi_code(KIMI, is_error=True), ["L3    [2026-07-25 17:20:02] /w/a.py [ERROR]\n", _row(1, 0, 0)], [], 1),
    (_legacy({"old": None, "new": "a\n"}), ["  - ''\n", _row(1, 1, 0)], [], 0),
    (_legacy([ONE, {"old": "q", "new": "r\ns"}]), [_row(2, 4, 3)], [], 0),
    (_legacy({"old": "missing", "new": "replacement"}, is_error=True), ["L3    [2026-06-21 00:00:01] /w/a.py [ERROR]\n", _row(1, 0, 0), "TOTAL: 1 edits across 1 files"], [], 1),
    (_legacy([ONE, ONE], is_error=True), [_row(2, 0, 0)], [], 2),
    (_kimi_code(KIMI) + _kimi_code({"path": "/w/b.py"})[2:] + _kimi_code("{")[2:], [_row(1, 3, 2), "TOTAL: 1 edits across 1 files"], ["/w/b.py", "?"], 0),
], ids=["trailing-newline", "one-sided-newline", "empty-old", "empty-new", "kimi-code-edit", "kimi-code-new-only", "kimi-code-old-only",
        "legacy-edit-key-wins", "kimi-code-errored", "legacy-null-old", "legacy-list", "errored", "errored-list", "no-edits-adds-no-file"])
def test_edits_report(tmp, records, present, absent, errors):
    code, out, _err = _util.run_main(_PW, tmp, [_util.write_jsonl(tmp + "/wire.jsonl", records), "--edits"])
    assert not code and all(p in out for p in present) and not any(a in out for a in absent), out
    assert out.count(" [ERROR]") == errors, out
