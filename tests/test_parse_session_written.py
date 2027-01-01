"""parse_session --written: every path the session's tool calls, shell commands and subagents wrote."""
# pylint: disable=protected-access
import lzma
import os
from pathlib import Path

import _util

_PS = _util.load(_util.script("parse_session.py"))


def _call(ident, name, cwd="/w", **tool_input):
    block = {"type": "tool_use", "id": ident, "name": name, "input": tool_input}
    return {"type": "assistant", "cwd": cwd, "message": {"role": "assistant", "content": [block]}}


def _result(ident, content, is_error=True):
    block = {"type": "tool_result", "tool_use_id": ident, "content": content, "is_error": is_error}
    return {"type": "user", "message": {"role": "user", "content": [block]}}


def _written(tmp, records, *extra, name="s.jsonl"):
    code, out, err = _util.run_main(_PS, tmp, [_util.write_jsonl(os.path.join(tmp, name), records), "--written", *extra])
    assert code is None and not err, (code, err)
    return out.splitlines()


def test_tool_and_shell_writes_sorted_and_distinct(tmp):
    records = [_call("a", "Write", file_path="/w/b.txt"), _call("b", "Edit", file_path="/w/a.txt"),
               _call("c", "NotebookEdit", notebook_path="/w/n.ipynb"), _call("i", "NotebookEdit", file_path="/w/m.ipynb"),
               _call("d", "PowerShell", cwd="C:\\w", command="echo x > C:\\w\\p.txt"),  # the Bash model misreads a backslash
               _call("e", "Bash", cwd="/w/sub", command="echo x > o.txt; touch ../t"),
               _call("g", "Read", file_path="/w/read.txt"), _call("h", "Bash", command="cat in.txt")]
    assert _written(tmp, records) == ["/w/a.txt", "/w/b.txt", "/w/m.ipynb", "/w/n.ipynb", "/w/sub/o.txt", "/w/t"]


def test_errored_call_keeps_paths_only_when_a_shell_command_ran(tmp):
    records = [_call("w", "Write", file_path="/w/lost.txt"), _result("w", "boom"),
               _call("t", "Bash", command="touch /w/denied"), _result("t", "<tool_use_error>no</tool_use_error>"),
               _call("x", "Bash", command="touch /w/ran; false"), _result("x", [{"type": "text", "text": " Exit code 1\n"}]),
               _call("s", "Edit", file_path="/w/also-lost"), _result("s", "Exit code 1"),
               _call("k", "Write", file_path="/w/kept.txt"), _result("k", "ok", is_error=False)]
    assert _written(tmp, records) == ["/w/kept.txt", "/w/ran"]


def test_malformed_records_are_skipped(tmp):
    bad_call = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": 7, "name": "Write", "input": {"file_path": "/w/no-id"}},
        {"type": "tool_use", "id": "i", "name": "Write", "input": "text"},
        {"type": "tool_use", "id": "j", "name": "Write", "input": {"file_path": ["/w/list"]}},
        {"type": "tool_use", "id": "k", "name": "Bash", "input": {"command": 3}}, "text", None]}}
    records = ["not json", "[]", "7", '{"message": "x"}', '{"message": {"content": "x"}}', bad_call,
               {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": 3, "content": None}]}},
               _call("ok", "Write", file_path="/w/ok.txt")]
    path = _util.write_jsonl(os.path.join(tmp, "m.jsonl"), records)  # written_paths directly: its own line reader is under test
    assert _PS._written().written_paths([path], _PS._open_text) == ["/w/ok.txt"]


def test_subagent_transcripts_join_a_single_file_once_and_a_directory_walk(tmp):
    _util.write_jsonl(os.path.join(tmp, "s.jsonl"), [_call("a", "Write", file_path="/w/main.txt")])
    subagents = os.path.join(tmp, "s", "subagents")
    os.makedirs(subagents)
    _util.write_jsonl(os.path.join(subagents, "agent-1.jsonl"), [_call("b", "Write", file_path="/w/sub1.txt")])
    with lzma.open(os.path.join(subagents, "agent-2.jsonl.xz"), "wt", encoding="utf-8") as fh:
        fh.write('{"type":"assistant","message":{"content":[{"type":"tool_use","id":"c","name":"Write",'
                 '"input":{"file_path":"/w/sub2.txt"}}]}}\n')
    Path(subagents, "notes.txt").touch()
    run = os.path.join(subagents, "workflows", "wf_1")
    os.makedirs(run)
    flow = _util.write_jsonl(os.path.join(run, "agent-3.jsonl"), [_call("d", "Write", file_path="/w/sub3.txt")])
    _util.write_jsonl(os.path.join(run, "journal.jsonl"), [{"type": "started", "key": "k", "agentId": "3"}])
    want = ["/w/main.txt", "/w/sub1.txt", "/w/sub2.txt", "/w/sub3.txt"]
    assert _util.run_main(_PS, tmp, [os.path.join(tmp, "s.jsonl"), "--written"])[1].splitlines() == want
    assert _util.run_main(_PS, tmp, [tmp, "--written"])[1].splitlines() == want
    assert _PS._written().with_subagents([os.path.join(tmp, "s.jsonl"), os.path.join(subagents, "agent-1.jsonl")]) == [
        os.path.join(tmp, "s.jsonl"), os.path.join(subagents, "agent-1.jsonl"), os.path.join(subagents, "agent-2.jsonl.xz"), flow]


def test_existing_keeps_only_paths_still_on_disk(tmp):
    kept, gone = os.path.join(tmp, "kept.txt"), os.path.join(tmp, "gone.txt")
    Path(kept).touch()
    records = [_call("a", "Write", file_path=kept), _call("b", "Write", file_path=gone)]
    assert _written(tmp, records) == sorted([kept, gone])
    assert _written(tmp, records, "--existing") == [kept]
