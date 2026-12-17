"""Suite for parse_session.py --agent-tasks: an agent result delivered without a read."""
import datetime

import _util

_PS = _util.load(_util.script("parse_session.py"))

_EPOCH = datetime.datetime(2026, 7, 30, 12, 0, 0)

_NOTIF = ("task-notification <tool-use-id>{tu}</tool-use-id>"
          "<task-id>{task}</task-id><status>{status}</status>"
          "<summary>{summary}</summary>")


def _ts(second=0):
    stamp = _EPOCH + datetime.timedelta(seconds=second)
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _tool_call(name, line=1, second=None, **over):
    event = {
        "type": "tool_call", "tool_name": name,
        "ts": _ts(line if second is None else second),
        "line": line, "tool_use_id": f"tu{line}", "tool_input": {},
        "paired_result": {},
    }
    event.update(over)
    return event


def _agent(line=1, second=None, detail="", **over):
    """An agent_spawn event, as `_build_tool_call_event` emits for `Agent`."""
    event = {
        "type": "agent_spawn", "tool_name": "Agent",
        "ts": _ts(line if second is None else second),
        "line": line, "tool_use_id": f"tu{line}", "tool_input": {},
        "agent_name": "worker", "agent_model": "(default)", "agent_bg": False,
        "agent_team": "(none)", "agent_prompt": "", "agent_subagent_type": "impl",
        "paired_result": {"detail": detail, "ts": _ts(line), "line": line},
        "detail": "Agent(worker)",
    }
    event.update(over)
    return event


def _queue_op(content, line=1, operation="enqueue"):
    return {"line": line, "type": "queue-operation", "ts": _ts(line),
            "operation": operation, "content": content,
            "raw": {"operation": operation, "content": content}}


def _has(report, needle):
    return needle in report


def test_agent_tasks_reports_a_result_delivered_in_the_notification(tmp):
    """An inline <result> is the delivery: the output file need not be read."""
    spawn = _agent(line=1, agent_bg=True, tool_use_id="tuF",
                   paired_result={"detail": "agentId: ag5 output_file: o.md"})
    notif = _queue_op(
        _NOTIF.format(tu="tuF", task="ag5", status="completed", summary="ok")
        + "<result>\n  final answer \n</result>", line=6)

    report = _PS.compute_agent_tasks([spawn], [notif])

    # Real notifications wrap the text in whitespace: N counts the stripped text.
    assert _has(report, "result delivered in notification (12 chars)"), report
    assert not _has(report, "never read"), report


def test_agent_tasks_flags_a_notification_with_an_empty_result(tmp):
    """An empty or whitespace-only <result> delivered nothing."""
    for body in ("", " \n\t "):
        spawn = _agent(line=1, agent_bg=True, tool_use_id="tuI",
                       paired_result={"detail": "agentId: ag3 output_file: o.md"})
        notif = _queue_op(
            _NOTIF.format(tu="tuI", task="ag3", status="completed", summary="ok")
            + f"<result>{body}</result>", line=6)

        report = _PS.compute_agent_tasks([spawn], [notif])

        assert _has(report, "(output file never read)"), report
        assert not _has(report, "delivered in notification"), report


def test_agent_tasks_reports_a_foreground_result_as_delivered(tmp):
    """A foreground agent's synchronous tool_result carries its result."""
    spawn = _agent(line=1, agent_bg=False,
                   paired_result={"detail": "\n final answer \n", "ts": _ts(3),
                                  "line": 2})

    report = _PS.compute_agent_tasks([spawn], [])

    assert _has(report, "result delivered in tool result (12 chars)"), report
    # One measure per entry: the completion summary counts the stripped text too.
    assert _has(report, "(FG result, 12 chars)"), report
    assert not _has(report, "never read"), report


def test_agent_tasks_does_not_call_an_errored_foreground_result_delivered(tmp):
    """A blocked or rejected foreground launch delivered nothing."""
    spawn = _agent(line=1, agent_bg=False,
                   paired_result={"detail": "PreToolUse:Agent hook error: no",
                                  "is_error": True, "ts": _ts(3), "line": 2})

    report = _PS.compute_agent_tasks([spawn], [])

    assert _has(report, "(output file never read)"), report
    assert not _has(report, "delivered in tool result"), report


def test_agent_tasks_flags_a_foreground_agent_with_an_empty_result(tmp):
    spawn = _agent(line=1, agent_bg=False,
                   paired_result={"detail": " \n", "ts": _ts(3), "line": 2})

    report = _PS.compute_agent_tasks([spawn], [])

    assert _has(report, "(output file never read)"), report
    assert not _has(report, "delivered in tool result"), report


def test_agent_tasks_still_flags_a_notification_without_a_result(tmp):
    spawn = _agent(line=1, agent_bg=True, tool_use_id="tuG",
                   paired_result={"detail": "agentId: ag6 output_file: o.md"})
    notif = _queue_op(
        _NOTIF.format(tu="tuG", task="ag6", status="completed", summary="ok"),
        line=6)

    report = _PS.compute_agent_tasks([spawn], [notif])

    assert _has(report, "(output file never read)"), report
    assert not _has(report, "delivered in notification"), report


def test_agent_tasks_prefers_the_read_line_over_the_inline_result(tmp):
    spawn = _agent(line=1, agent_bg=True, tool_use_id="tuH",
                   paired_result={"detail": "agentId: ag8 output_file: o.md"})
    notif = _queue_op(
        _NOTIF.format(tu="tuH", task="ag8", status="completed", summary="ok")
        + "<result>final answer</result>", line=6)
    read = _tool_call("Read", line=7, tool_input={"file_path": "o.md"},
                      paired_result={"detail": "hello"})

    report = _PS.compute_agent_tasks([spawn, read], [notif])

    assert _has(report, "read L7"), report
    assert not _has(report, "delivered in notification"), report


def main():
    return _util.runner(_util.collect(globals()), tmp_prefix="agenttasks_")


if __name__ == "__main__":
    raise SystemExit(main())
