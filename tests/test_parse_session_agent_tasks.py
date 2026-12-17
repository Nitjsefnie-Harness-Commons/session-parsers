"""Suite for parse_session.py --agent-tasks: an agent result delivered without a read."""
import datetime

import _util

_PS = _util.load(_util.script("parse_session.py"))

_EPOCH = datetime.datetime(2026, 7, 30, 12, 0, 0)

_NOTIF = ("task-notification <tool-use-id>tuF</tool-use-id>"
          "<task-id>ag5</task-id><status>completed</status><summary>ok</summary>")


def _ts(second=0):
    stamp = _EPOCH + datetime.timedelta(seconds=second)
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _agent(agent_bg, paired_result, **over):
    """An agent_spawn event, as `_build_tool_call_event` emits for `Agent`."""
    event = {
        "type": "agent_spawn", "tool_name": "Agent", "ts": _ts(1), "line": 1,
        "tool_use_id": "tuF", "tool_input": {}, "agent_name": "worker",
        "agent_model": "(default)", "agent_bg": agent_bg, "agent_team": "(none)",
        "agent_prompt": "", "agent_subagent_type": "impl",
        "paired_result": paired_result, "detail": "Agent(worker)",
    }
    event.update(over)
    return event


def _queue_op(content, line=6):
    return {"line": line, "type": "queue-operation", "ts": _ts(line),
            "operation": "enqueue", "content": content,
            "raw": {"operation": "enqueue", "content": content}}


def _check(report, present, absent):
    assert all(p in report for p in present), (present, report)
    assert not any(a in report for a in absent), (absent, report)


def test_agent_tasks_reports_a_result_delivered_in_the_notification(tmp):
    """An inline <result> is the delivery; an empty one, or a read, wins over it."""
    spawn = _agent(True, {"detail": "agentId: ag5 output_file: o.md"})
    read = {"type": "tool_call", "tool_name": "Read", "ts": _ts(7), "line": 7,
            "tool_use_id": "tu7", "tool_input": {"file_path": "o.md"},
            "paired_result": {"detail": "hello"}}
    for suffix, events, present, absent in (
            # Real notifications wrap the text in whitespace: N counts it stripped.
            ("<result>\n  final answer \n</result>", [],
             ["result delivered in notification (12 chars)"], ["never read"]),
            ("<result></result>", [], ["(output file never read)"],
             ["delivered in notification"]),
            ("<result> \n\t </result>", [], ["(output file never read)"],
             ["delivered in notification"]),
            ("", [], ["(output file never read)"], ["delivered in notification"]),
            ("<result>final answer</result>", [read], ["read L7"],
             ["delivered in notification"])):
        report = _PS.compute_agent_tasks([spawn] + events, [_queue_op(_NOTIF + suffix)])
        _check(report, present, absent)


def test_agent_tasks_reports_a_foreground_result_as_delivered(tmp):
    """A foreground tool_result is the result; an error or empty one is not."""
    for detail, is_error, present, absent in (
            # One measure per entry: the completion summary counts the stripped text too.
            ("\n final answer \n", False, ["result delivered in tool result (12 chars)",
                                           "(FG result, 12 chars)"], ["never read"]),
            ("PreToolUse:Agent hook error: no", True, ["(output file never read)"],
             ["delivered in tool result"]),
            (" \n", False, ["(output file never read)"], ["delivered in tool result"])):
        spawn = _agent(False, {"detail": detail, "is_error": is_error,
                               "ts": _ts(3), "line": 2})
        _check(_PS.compute_agent_tasks([spawn], []), present, absent)


def main():
    return _util.runner(_util.collect(globals()), tmp_prefix="agenttasks_")


if __name__ == "__main__":
    raise SystemExit(main())
