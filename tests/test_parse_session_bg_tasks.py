"""Suite for parse_session.py --bg-tasks: which background tasks count as read.

The drive-spelling tests need a real file at a drive-letter path (a missing
output file is never flagged), so they run on Windows only.
"""
import os

import _util

_PS = _util.load(_util.script("parse_session.py"))

TS = "2026-07-30T00:00:0{}Z"


def _gitbash(win_path):
    p = win_path.replace("\\", "/")
    return f"/{p[0].lower()}{p[2:]}"  # C:/x/y -> /c/x/y


def _cygdrive(win_path):
    p = win_path.replace("\\", "/")
    return f"/cygdrive/{p[0].lower()}{p[2:]}"


def _events(win_out, read_event=None):
    launch = {
        "type": "tool_call", "tool_name": "Bash", "ts": TS.format(1), "line": 1,
        "tool_use_id": "tu1",
        "tool_input": {"command": "sleep 1", "run_in_background": True},
        "paired_result": {"detail": (
            "Command running in background with ID: abc123\n"
            f"Output is being written to: {win_out}. You will be notified"
        )},
    }
    delivered = {
        "type": "user_message", "ts": TS.format(3), "line": 3,
        "detail": "<task-notification><task-id>abc123</task-id>done</task-notification>",
    }
    events = [launch, delivered]
    if read_event is not None:
        read_event.update({"ts": TS.format(4), "line": 4})
        events.append(read_event)
    meta = [{
        "type": "queue-operation", "operation": "enqueue", "ts": TS.format(2), "line": 2,
        "content": (
            "task-notification <task-id>abc123</task-id>"
            "<status>completed</status>"
            f"<output-file>{win_out}</output-file>"
            "<summary>task finished</summary>"
        ),
    }]
    return events, meta


def _report(tmp, read_event):
    win_out = _util.output_file(tmp, "abc123.output")
    events, meta = _events(win_out, read_event)
    return _PS.compute_bg_tasks(events, meta)


def _read_tool(path):
    return {"type": "tool_call", "tool_name": "Read",
            "tool_input": {"file_path": path}, "paired_result": {}}


def _shell(cmd):
    return {"type": "tool_call", "tool_name": "Bash",
            "tool_input": {"command": cmd}, "paired_result": {}}


def test_windows_spellings_count_as_read(tmp):
    if os.name != "nt":
        return
    win_out = os.path.join(tmp, "abc123.output")
    for spelling in (win_out, win_out.replace("\\", "/"),
                     _gitbash(win_out), _cygdrive(win_out)):
        report = _report(tmp, _read_tool(spelling))
        assert "NOTIFIED BUT NEVER READ:" not in report, spelling
        assert "1 full" in report, spelling


def test_shell_gitbash_read_counts(tmp):
    if os.name != "nt":
        return
    win_out = os.path.join(tmp, "abc123.output")
    for cmd in (f"tail -20 {_gitbash(win_out)}",
                f"grep foo {_cygdrive(win_out)}",
                f"cat '{_gitbash(win_out)}'"):
        report = _report(tmp, _shell(cmd))
        assert "NOTIFIED BUT NEVER READ:" not in report, cmd
        assert "1 full" in report, cmd


def test_indirect_shell_reads_count(tmp):
    # A variable-built path, a loop over ids and an interpreter are all reads.
    out = os.path.join(tmp, "abc123.output")
    for cmd in (f"T={tmp}; tail -c 900 $T/abc123.output",
                f"for f in abc123 x; do tail -20 {tmp}/$f.output; done",
                f"python3 - <<'PY'\nprint(open('{out}').read())\nPY"):
        report = _report(tmp, _shell(cmd))
        assert "NOTIFIED BUT NEVER READ:" not in report, cmd
    # #404: cut prints the content too.
    report = _report(tmp, _shell(f"cut -c1-900 {out}"))
    assert "NOTIFIED BUT NEVER READ:" not in report
    report = _report(tmp, _shell("ls abc123.output"))
    assert "NOTIFIED BUT NEVER READ:" in report


def test_unread_task_still_flagged(tmp):
    # Control: with no read the task is notified-never-read.
    report = _report(tmp, None)
    assert "NOTIFIED BUT NEVER READ:" in report
    assert "1 notified-never-read" in report


def test_request_snapshot_copy_of_a_launch_does_not_hide_the_task(tmp):
    # An api-request-blob replay of the launch must not replace the real one.
    out = os.path.join(tmp, "b1.output")
    use = {"type": "tool_use", "id": "tu1", "name": "Bash",
           "input": {"command": "sleep 1", "run_in_background": True}}
    records = [
        {"type": "assistant", "timestamp": TS.format(1),
         "message": {"role": "assistant", "content": [use]}},
        {"type": "user", "timestamp": TS.format(2), "message": {
            "role": "user", "content": [{
                "type": "tool_result", "tool_use_id": "tu1",
                "content": ("Command running in background with ID: b1. "
                            f"Output is being written to: {out}.")}]}},
        {"type": "api-request-blob", "sessionId": "s", "hash": "x",
         "message": {"role": "assistant", "content": [use]}},
    ]
    report = _PS.compute_bg_tasks(*_util.linked_events(_PS, tmp, records))
    assert "Totals: 1 tasks" in report, report
    assert "1 launched-never-notified" in report, report


def _launch(tmp, detail, structured=None, name="Bash", notice=None):
    """The report on one call without `run_in_background` whose result reads `detail`."""
    records = [
        {"type": "assistant", "timestamp": TS.format(1), "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "tu1", "name": name, "input": {"command": "make all"}}]}},
        {"type": "user", "timestamp": TS.format(2), "toolUseResult": structured, "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": detail}]}},
    ]
    if notice:
        records.append({"type": "queue-operation", "operation": "enqueue", "timestamp": TS.format(3),
                        "content": f"<task-notification><task-id>b1</task-id>{notice}</task-notification>"})
        records.append({"type": "queue-operation", "operation": "dequeue", "timestamp": TS.format(4)})
    return _PS.compute_bg_tasks(*_util.linked_events(_PS, tmp, records))


def test_a_command_moved_to_the_background_is_a_task(tmp):
    # By the user (Ctrl+B), at its timeout, or so that a message reaches the agent.
    out = _util.output_file(tmp, "b1.output")
    ended = f"<output-file>{out}</output-file><status>failed</status><summary>failed</summary>"
    for moved in ("Command was manually backgrounded by user with ID: b1.",
                  "line one\nCommand did not complete within its 120s timeout and was moved to the background (ID: b1).",
                  "Command was moved to the background (ID: b1) so that a message can reach you."):
        detail = f"{moved} Output is being written to: {out}. You will be notified"
        for structured in (None, {"backgroundTaskId": "b1"}):
            report = _launch(tmp, detail, structured)
            assert "1 launched-never-notified" in report and "cmd: make all" in report, report
            assert "1 notified-never-read" in _launch(tmp, detail, structured, notice=ended), detail


def test_a_monitor_is_a_task_with_nothing_left_to_read(tmp):
    detail = "Monitor started (task b1, persistent). You will be notified on each event."
    event = "<summary>Monitor event: \"log\"</summary><event>x</event>"
    ended = f"<output-file>{_util.output_file(tmp, 'b1.output')}</output-file><status>killed</status>"
    for notice in (None, event):
        assert "1 launched-never-notified" in _launch(tmp, detail, {"taskId": "b1"}, "Monitor", notice)
    assert "Totals: 1 tasks  (1 full" in _launch(tmp, detail, {"taskId": "b1"}, "Monitor", ended)


def test_a_command_that_prints_a_launch_line_is_no_task(tmp):
    printed = "Command running in background with ID: b1. Output is being written to: /tmp/b1.output."
    assert "Totals: 0 tasks" in _launch(tmp, printed, {"stdout": printed})
