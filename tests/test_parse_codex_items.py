"""parse_codex on a rollout of `paginated` history mode, whose events are item_completed records, and on opened web pages."""
import _util
import pytest

_PC = _util.load(_util.script("parse_codex.py"))


def _line(second, rtype, **payload):
    return {"timestamp": f"2026-12-01T10:00:{second:02d}.000Z", "type": rtype, "payload": payload}


def _item(second, itype, **item):
    return _line(second, "event_msg", type="item_completed", turn_id="t1", item={"type": itype, "id": f"i{second}", **item})


def _exec(second, src, output=None):
    call = _line(second, "response_item", type="custom_tool_call", call_id=f"c{second}", name="exec", input=src)
    return [call] if output is None else [call, _line(second + 1, "response_item", type="custom_tool_call_output", call_id=f"c{second}", output=output)]


def _command(second, argv, code, output="", status=None):
    return _item(second, "CommandExecution", command=argv, cwd="file:///w%20x", status=status or ("failed" if code else "completed"),
                 aggregated_output=output, exit_code=code)


def _tokens(second):
    usage = {"input_tokens": 1000, "output_tokens": 0, "total_tokens": 1000}
    return _line(second, "event_msg", type="token_count", info={"total_token_usage": usage, "last_token_usage": usage})


ITEMS = [_line(0, "session_meta", id="s1", history_mode="paginated"), _item(1, "UserMessage", content=[{"type": "text", "text": "Fix it."}, {"type": "image"}]),
         _item(2, "Reasoning", summary_text=["Look", "first"]), _item(3, "Reasoning", summary_text=[]),
         _item(4, "AgentMessage", content=[{"type": "Text", "text": "Fixed."}], phase="final_answer"),
         _item(5, "Extension", kind="web.search", query="jsonl", action={"type": "search", "query": "jsonl"}, results=[{}, {}]),
         _item(6, "Extension", kind="web.search", query="u", action={"type": "openPage", "url": "https://a.example"}), _item(7, "Extension", kind="clock.sleep"),
         _item(8, "SubAgentActivity", kind="started", agent_path="/root/check"), _item(38, "SubAgentActivity", kind="completed", agent_path="/root/check"),
         _item(39, "McpToolCall", server="docs", tool="find", arguments={"q": 1}, status="failed", duration={"secs": 2, "nanos": 500000000}),
         _item(40, "ContextCompaction"), _line(41, "event_msg", type="item_completed", item="x")]
CALLS = [*_exec(1, 'await Promise.all([tools.exec_command({cmd:"git status"}), tools.exec_command({cmd:"make test"})])', "Script completed\n"),
         _command(3, ["/bin/bash", "-lc", "git status"], 0), _command(4, ["/bin/bash", "-lc", "make test"], 2, "1 failed\n"),
         _command(5, ["rm", "a b"], None, status="declined"), *_exec(6, 'tools.exec_command({cmd:"sleep 99"})', "Script running with cell ID 1"),
         *_exec(8, 'tools.exec_command({cmd:"make run"})'), *_exec(9, 'tools.exec_command({cmd:"git status"})')]
SEARCH = [_line(1, "turn_context", model="gpt-6.1-sol"), *(_line(n, "response_item", type="web_search_call", action=action) for n, action in (
    (2, {"type": "search", "query": "jsonl"}), (3, {"type": "open_page", "url": "https://b.example"}), (4, {"type": "find_in_page", "query": "x"}))), _tokens(5)]


@pytest.mark.parametrize("records, mode, present, absent", [
    (ITEMS, "--conversation", ["USER\nFix it.\n", "ASSISTANT [final_answer]\nFixed."], []),
    (ITEMS, "--last-assistant-message", ["Fixed.\n"], []),
    (ITEMS, "--thinking", ["THINKING\nLook first\n"], ["10:00:03"]),
    (ITEMS, "--stats", ["User msgs:  1\n", "Asst msgs:  1\n", "Reasoning:  1\n"], []),
    (ITEMS, "--websearch", ["(2 hits)  jsonl\n", "\n1 web searches"], []),
    (ITEMS, "--timeline", ["WEBPAGE openPage  https://a.example\n", "CONTEXT-COMPACTED"], ["clock"]),
    (ITEMS, "--subagents", ["/root/check", "{'started': 1, 'completed': 1}  span=30.0s\n"], []),
    (ITEMS, "--mcp", ["docs.find  ERR  2.5s\n"], []),
    (CALLS, "--commands", ["wd=/w x\ngit status\n", "wd=/w x  [FAILED exit=2]\nmake test\n", "[FAILED declined]\nrm 'a b'\n", "sleep 99\n", "make run\n", "\n5 commands"], []),
    (CALLS[:2], "--commands", ["git status\n", "\n1 commands"], []),
    (CALLS, "--shell-errors", ["FAILED  exit=2\n  cmd: make test\n  out: 1 failed\n", "FAILED  declined\n  cmd: rm 'a b'\n", "\n2 failures"], []),
    (CALLS, "--timeline", ["TOOL exec(exec_command)"], ["CommandExecution", "item_completed"]),
    (SEARCH, "--websearch", ["jsonl\n", "\n1 web searches"], ["None"]),
    (SEARCH, "--cache", ["$0.012"], []),
])
def test_a_mode_reads_item_events_and_opened_pages(tmp, records, mode, present, absent):
    code, out, err = _util.run_main(_PC, tmp, [_util.write_jsonl(tmp + "/rollout.jsonl", records), mode])
    assert not code and all(p in out for p in present) and not any(a in out for a in absent), out + err
