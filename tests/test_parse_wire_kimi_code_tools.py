"""parse_wire's shell, sub-agent and compaction figures, for Kimi Code's tools and kimi-cli's."""
import _util
import pytest

_PW = _util.load(_util.script("parse_wire.py"))
T = _util.WIRE_T


def _call(second, name, args, output=None, error=False):
    call = _util.wire_loop(T + second * 1000, 1, type="tool.call", toolCallId=f"c{second}", name=name, args=args)
    result = {"output": output, "isError": error}
    return [call] if output is None else [call, _util.wire_loop(T + second * 1000 + 500, 1, type="tool.result", toolCallId=f"c{second}", result=result)]


def _legacy_call(second, name, args, **value):
    return [_util.wire_legacy(second, "ToolCall", id=f"c{second}", function={"name": name, "arguments": args}),
            _util.wire_legacy(second + 1, "ToolResult", tool_call_id=f"c{second}", return_value=value)]


KIMI = [{"type": "metadata", "protocol_version": "1.4", "created_at": T},
        *_call(1, "Bash", {"command": "make test"}, "1 FAILED\nCommand failed with exit code: 2.", error=True),
        *_call(2, "Bash", {"command": "grep error log"}, "error\nCommand failed with exit code: 3."),
        *_call(3, "Bash", {"command": "sleep 99"}, "Command killed by timeout (60s)", error=True),
        *_call(4, "Agent", {"description": "Read\nlogs", "subagent_type": "explore"}, "agent_id: a\nactual_subagent_type: coder\nstatus: completed\n\n[summary]\nstatus: x"),
        *_call(5, "Agent", {"prompt": "Fix it"}, "task_id: agent-b\nstatus: running\nactual_subagent_type: coder\n\nnext_step: wait"),
        *_call(6, "Agent", {"description": "Slow", "subagent_type": "plan"}, "task_id: agent-c\nstatus: running"),
        *_call(7, "Agent", {"description": "Denied"}, "blocked", error=True), *_call(8, "Agent", {"description": "Lost"}),
        *_call(9, "AgentSwarm", {"description": "Survey"}, "<agent_swarm_result>\n<summary>completed: 2, failed: 1</summary>"),
        _util.wire_context('<notification id="task:agent-b:failed" category="task">', "background_task", T + 9900),
        {"type": "full_compaction.begin", "source": "auto", "time": T + 10000}, {"type": "full_compaction.cancel", "time": T + 11000},
        {"type": "full_compaction.begin", "source": "auto", "time": T + 12000},
        {"type": "context.apply_compaction", "summary": "so far", "compactedCount": 9, "time": T + 13000}, {"type": "full_compaction.complete", "time": T + 13000}]
LEGACY = [{"type": "metadata", "protocol_version": "1.10"},
          *_legacy_call(1, "Shell", '{"command": "make lint"}', is_error=True, output="bad", message="Command failed with exit code: 127."),
          *_legacy_call(3, "Shell", '{"command": "cat log"}', is_error=False, output="Traceback: error", message=""),
          *_legacy_call(5, "Agent", '{"description": "Look"}', is_error=False, output="status: completed", message=""),
          _util.wire_legacy(7, "SubagentEvent", parent_tool_call_id="c5", agent_id="a1", subagent_type="coder", event={"type": "TurnBegin"})]


@pytest.mark.parametrize("records, mode, present, absent", [
    (KIMI, "--commands", ["  $ make test\n", "  $ grep error log\n"], []),
    (KIMI, "--tools", ["Bash(make test)"], ["Bash({"]),
    (KIMI, "--shell-errors", ["]  exit=2\n    $ make test\n", "]  is_error\n    $ sleep 99\n", "Total: 2 shell errors"], ["grep"]),
    (LEGACY, "--shell-errors", ["]  exit=127\n    $ make lint\n", "Total: 1 shell errors"], ["cat log"]),
    (KIMI, "--subagents", ["Total sub-agent calls: 6\n", "] Agent(Read logs)  type=coder  completed\n", "] Agent(Fix it)  type=coder  failed\n",
                           "] Agent(Slow)  type=plan  running\n", "] Agent(Denied)  type=?  error\n", "] Agent(Lost)  type=?  no result\n",
                           "] AgentSwarm(Survey)  type=?  completed: 2, failed: 1\n"], ["subagent events"]),
    (LEGACY, "--subagents", ["Total subagent events: 1\n", "Parent tool_call_id: c5  (1 events)\n", "agent=a1  type=coder  event=TurnBegin\n"], ["calls"]),
    (KIMI[:3], "--subagents", ["(no subagent events found)"], ["Total"]),
    (KIMI, "--stats", ["Compactions:1"], []),
])
def test_a_mode_reads_both_formats_tools(tmp, records, mode, present, absent):
    code, out, err = _util.run_main(_PW, tmp, [_util.write_jsonl(tmp + "/wire.jsonl", records), mode])
    assert not code and all(p in out for p in present) and not any(a in out for a in absent), out + err
