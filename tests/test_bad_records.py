"""A record with a field of the wrong type costs at most itself, in every parser and in the modes that read it later."""
import functools
import os

import _util
import pytest

_W, _T, _L = _util.WIRE_T, "2026-12-01T10:00:00Z", _util.wire_legacy


def _rec(kind, key, **fields):
    return {"type": kind, "timestamp": _T, key: fields}


def _claude(tokens, *blocks):
    return _rec("assistant", "message", role="assistant", id="m", usage={"input_tokens": tokens, "cache_creation": "x"}, content=list(blocks)) | {"uuid": f"u{tokens}", "requestId": "r"}


_msg = functools.partial(_rec, "message", "message", role="assistant")
_codex = functools.partial(_rec, "event_msg", "payload")
_CASES = {  # parser, its modes, the records it keeps (the last one follows the bad ones), the records it rejects
    "session": ("parse_session", "--stats --user --timeline --bg-tasks --agent-tasks --cache", [
        _claude(1, {"type": "tool_use", "id": "t", "name": "Agent", "input": "x"}), {"type": "attachment", "attachment": {"type": "queued_command", "commandMode": "prompt", "origin": {"kind": "human"}, "prompt": ["x"]}}, _claude(2)], [_claude(9, "x"), {"type": "attachment", "attachment": "x"}, {"type": "user", "message": "x"}]),
    "kimi": ("parse_wire", "--stats --timeline --turns", [
        {"type": "metadata", "created_at": _W}, _rec("context.append_message", "message", role="assistant", toolCalls=[{"type": "function", "name": "Shell", "arguments": "[1]"}]), {"type": "usage.record", "time": _W, "usage": {"output": 1}}], [_rec("context.append_message", "message", role="assistant", content=[{"type": "text", "text": "a"}], toolCalls=["x"]), {"type": "context.append_loop_event", "event": "x"}, {"type": "usage.record", "usage": "x"}]),
    "legacy": ("parse_wire", "--stats --cache --subagents --files", [
        {"type": "metadata"}, _L(1, "StatusUpdate", token_usage="x"), _L(2, "SubagentEvent", event=7), _L(3, "ToolCall", function={"name": "Shell", "arguments": "[1]"}), _L(4, "TurnEnd")], [{"timestamp": 1, "message": "x"}, {"timestamp": 1, "message": {"type": [1]}}, _L(1, "ToolCall", function="x")]),
    "pi": ("parse_pi", "--stats --timeline", [_msg(content="a"), _msg(content="b")], [{"type": "message", "message": "x"}, _msg(usage="x"), _msg(content=7)]),
    "codex": ("parse_codex", "--stats --cache --files", [_codex(type="agent_message", message="a"), _codex(type="agent_message", message="b")], [_codex(type="token_count", info="x"), _codex(type="patch_apply_end", changes=7), _rec("response_item", "payload", type="message", content=7)]),
}


@pytest.mark.parametrize("parser, modes, good, bad", _CASES.values(), ids=_CASES.keys())
def test_a_rejected_record_leaves_the_report_of_the_file_without_it(tmp, parser, modes, good, bad):
    module, path = _util.load(_util.script(f"{parser}.py")), os.path.join(tmp, "s.jsonl")
    for mode in modes.split():
        code, want, err = _util.run_main(module, tmp, [_util.write_jsonl(path, [*good[:-1], *["not json"] * len(bad), good[-1]]), mode])  # an invalid line counts as its report does
        code2, got, err2 = _util.run_main(module, tmp, [_util.write_jsonl(path, [*good[:-1], *bad, good[-1]]), mode])
        assert (code, err, code2, err2, got.replace("Malformed record", "Invalid JSON")) == (None, "", None, "", want), mode
