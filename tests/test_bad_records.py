"""A record of the wrong shape or a value of the wrong type costs at most itself, in every parser and its report modes."""
import builtins
import functools
import os
import subprocess
import sys

import _util
import pytest

_W, _T, _L = _util.WIRE_T, "2026-12-01T10:00:00Z", _util.wire_legacy


def _rec(kind, key, **fields):
    return {"type": kind, "timestamp": _T, key: fields}


def _claude(tokens, *blocks):
    return _rec("assistant", "message", role="assistant", id="m", usage={"input_tokens": tokens}, content=list(blocks)) | {"uuid": f"u{tokens}", "requestId": "r"}


_msg = functools.partial(_rec, "message", "message", role="assistant")
_kimi = functools.partial(_rec, "context.append_message", "message", role="assistant")
_codex = functools.partial(_rec, "event_msg", "payload")
_CASES = {  # parser, its modes, the records it keeps (the last one follows the bad ones), the records it rejects
    "session": ("parse_session", "--stats --user --timeline --bg-tasks --agent-tasks --cache --cache+--find-linegrep", [
        _claude(1, {"type": "tool_use", "id": "t", "name": "Agent", "input": "x"}), {"type": "attachment", "attachment": {"type": "queued_command", "commandMode": "prompt", "origin": {"kind": "human"}, "prompt": ["x"]}}, _claude(2)], [_claude(9, "x"), {"type": "attachment", "attachment": "x"}, {"type": "user", "message": "x"}]),
    "kimi": ("parse_wire", "--stats --timeline --turns", [
        {"type": "metadata", "created_at": _W}, _kimi(toolCalls=[{"type": "function", "name": "Shell", "arguments": "[1]"}]), {"type": "usage.record", "time": _W, "usage": {"output": 1}}], [_kimi(content=[{"type": "text", "text": "a"}], toolCalls=["x"]), {"type": "context.append_loop_event", "event": "x"}, {"type": "usage.record", "usage": "x"}]),
    "legacy": ("parse_wire", "--stats --cache --subagents --files", [
        {"type": "metadata"}, _L(1, "StatusUpdate", token_usage="x"), _L(2, "SubagentEvent", event=7), _L(3, "ToolCall", function={"name": "Shell", "arguments": "[1]"}), _L(4, "TurnEnd")], [{"timestamp": 1, "message": "x"}, {"timestamp": 1, "message": {"type": [1]}}, _L(1, "ToolCall", function="x")]),
    "pi": ("parse_pi", "--stats --timeline --tokens", [_msg(content="a"), _msg(content="b")], [{"type": "message", "message": "x"}, _msg(usage="x"), _msg(content=7)]),
    "codex": ("parse_codex", "--stats --cache --files", [_codex(type="agent_message", message="a"), _codex(type="agent_message", message="b")], [_codex(type="token_count", info="x"), _codex(type="patch_apply_end", changes=7), _rec("response_item", "payload", type="message", content=7)]),
}


def _read(text):
    return {"type": "function", "id": text, "name": "Read", "arguments": {"path": text}}


_VALUES = {  # the records that hold three values, counts or texts; the session's tool input keeps its own numbers
    "session": lambda count, text: [_claude(3) | {"requestId": "q", "message": {"role": "assistant", "usage": {"cache_creation": {"ephemeral_5m_input_tokens": count}}, "content": [{"type": "tool_use", "id": text, "name": "Read", "input": {"file_path": text, "id": 7, "timestamp": 8}}]}}],
    "kimi": lambda count, text: [_kimi(toolCalls=[_read(text)]), {"type": "usage.record", "time": _W, "model": text, "usage": {"output": 5}}],
    "legacy": lambda count, text: [_L(5, "StatusUpdate", token_usage={"output": count}), _L(6, "ToolCall", id=text, function=_read(text))],
    "pi": lambda count, text: [_msg(model=text, usage={"input": 5, "cost": {"total": count}}, content=[{"type": "toolCall", "id": text, "name": "bash"}])],
    "codex": lambda count, text: [_codex(type="token_count", info={"total_token_usage": {"input_tokens": 5}, "last_token_usage": {"input_tokens": count}}), _rec("response_item", "payload", type="function_call", call_id=text, name=text, arguments="")],
}


@pytest.mark.parametrize("name", _CASES)
def test_a_wrong_record_or_value_costs_at_most_itself(tmp, name):
    parser, modes, good, bad = _CASES[name]
    module, path, notes = _util.load(_util.script(f"{parser}.py")), os.path.join(tmp, "s.jsonl"), set()

    def run(mode, *records):
        code, out, err = _util.run_main(module, tmp, [_util.write_jsonl(path, [*good[:-1], *records, good[-1]]), *mode.split("+")])
        assert code is None, (mode, err)
        return out, err

    for mode in modes.split():
        report, err = run(mode, *bad)
        # An invalid line counts as the report of a rejected one does.
        if "+" not in mode:  # a filter search counts the lines' own substrings
            assert (report.replace("Malformed record", "Invalid JSON"), err) == run(mode, *["not json"] * len(bad)), mode
        report, note = run(mode, *_VALUES[name]("x", [1]))
        assert (report, "") == run(mode, *_VALUES[name](0, "")), mode
        notes.add(note)
    # A mode that reads none of them prints no note.
    assert notes - {""} == {"note: 3 values of the wrong type were ignored\n"}


@pytest.mark.parametrize("modes", ["--context-growth", "--reply-latency", "--branches", "--stats --and --context-growth --and --reply-latency"])
def test_a_mode_that_reads_its_files_again_ignores_a_wrong_value_there(tmp, modes):
    module, path = _util.load(_util.script("parse_session.py")), os.path.join(tmp, "a.jsonl")
    prompt = _rec("user", "message", role="user", content=[{"type": "text", "text": "hi"}]) | {"uuid": "p"}
    _util.write_jsonl(os.path.join(tmp, "b.jsonl"), [prompt | {"uuid": "q"}, _claude(4)])

    def run(tokens, text):
        answer = _claude(5) | {"parentUuid": "p"}
        answer["message"]["usage"]["output_tokens"] = tokens
        wrong = _rec("user", "message", role="user", content=[{"type": "text", "text": text}]) | {"uuid": "w", "parentUuid": "u5"}
        _util.write_jsonl(path, [prompt, answer, wrong])
        return _util.run_main(module, tmp, [tmp, *modes.split()])

    code, report, err = run("x", 7)
    assert (code, err) == (None, "note: 2 values of the wrong type were ignored\n")
    assert (None, report, "") == run(0, "")


def test_a_value_a_later_filter_exposes_is_counted_in_the_notes(tmp):
    later, other = _claude(2) | {"later": 1}, _claude("x") | {"requestId": "q"}
    later["message"]["model"], other["message"]["id"] = 5, "n"
    path = _util.write_jsonl(os.path.join(tmp, "s.jsonl"), [_claude(1), later, other])
    _code, _out, err = _util.run_main(_util.load(_util.script("parse_session.py")), tmp, [path, "--cache", "--find-linegrep"])
    assert err == "note: 1 value of the wrong type was ignored\n" * 2, err


def test_a_wrong_cumulative_count_or_model_moves_no_tokens(tmp):
    """The counter snapshot is skipped whole, and the model declared before a wrong one stays in force."""
    def run(count, model):
        records = [_rec("turn_context", "payload", model="gpt-5"), _tokens(100), _tokens(count), _rec("turn_context", "payload", model=model), _tokens(300)]
        return _util.run_main(_util.load(_util.script("parse_codex.py")), tmp, [_util.write_jsonl(os.path.join(tmp, "r.jsonl"), records), "--context-growth"])

    def _tokens(count):
        return _codex(type="token_count", info={"total_token_usage": {"input_tokens": count, "output_tokens": 1}, "last_token_usage": {"input_tokens": 100}})

    _code, report, note = run("x", [1])
    assert "gpt-5" in report.splitlines()[2] and "          200 " in report.splitlines()[2], report
    assert note == "note: 2 values of the wrong type were ignored\n"


@pytest.mark.parametrize("name", _CASES)
def test_a_line_cut_inside_a_character_costs_only_itself(tmp, name):
    """What a full disk or a killed writer leaves at the end of a transcript."""
    parser, _modes, good, _bad = _CASES[name]
    path = _util.write_jsonl(os.path.join(tmp, "s.jsonl"), good)
    with open(path, "ab") as fh:
        fh.write('{"type": "user", "text": "caf\u00e9'.encode()[:-1])
    code, out, err = _util.run_main(_util.load(_util.script(f"{parser}.py")), tmp, [path, "--stats"])
    assert not code and "SESSION STATISTICS" in out, err


@pytest.mark.parametrize("parser", ["parse_session", "parse_wire", "parse_codex", "parse_pi"])
def test_a_file_that_may_not_be_read_is_an_error_not_an_empty_session(tmp, monkeypatch, parser):
    module, real = _util.load(_util.script(f"{parser}.py")), builtins.open
    assert _util.run_main(module, tmp, [tmp, "--stats"])[0], "a directory without a session"
    for folder in "ab":
        os.mkdir(os.path.join(tmp, folder))
        path = _util.write_jsonl(os.path.join(tmp, folder, "wire.jsonl"), [{}])

    def refuse(file, *args, **kwargs):
        if str(file) == path:
            raise PermissionError(13, "Permission denied", path)
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refuse)    # root reads a file of mode 0
    for target in (path, tmp):  # a directory's other files are still reported
        code, out, err = _util.run_main(module, tmp, [target, "--stats"])
        assert (code, err, "SESSION STATISTICS" in out) == (1, f"error: cannot read {path}: Permission denied\n", target == tmp)


@pytest.mark.parametrize("parser", ["parse_session", "parse_wire", "parse_codex"])
def test_an_output_file_that_cannot_be_written_is_one_error_line(tmp, parser):
    path, output = _util.write_jsonl(os.path.join(tmp, "s.jsonl"), [{}]), os.path.join(tmp, "none", "x")
    code, out, err = _util.run_main(_util.load(_util.script(f"{parser}.py")), tmp, [path, "--stats", "-o", output])
    told = f"{code}\n{err}" if isinstance(code, str) else err
    assert code and not out and told.count("none") == 1 and "Traceback" not in told


@pytest.mark.parametrize("name", _CASES)
def test_a_reader_that_has_seen_enough_ends_the_report_quietly(tmp, name):
    """`parse-session FILE --timeline | head`"""
    parser, _modes, good, _bad = _CASES[name]
    path = _util.write_jsonl(os.path.join(tmp, "s.jsonl"), good)
    read, write = os.pipe()
    os.close(read)
    run = subprocess.run([sys.executable, _util.script(f"{parser}.py"), path, "--timeline"], stdout=write, stderr=subprocess.PIPE, text=True, check=False, timeout=120)
    os.close(write)
    assert (run.stderr, run.returncode) == ("", 0)
