"""Suite for --bg-tasks shell reads whose command exited nonzero.

An ``Exit code N`` shell result ran and is a read; a result that never ran
(hook block, tool_use_error, rejection) or found no output file is not.
``read=L<n>`` names the crediting call: L4 errored, L6 a clean read.
"""
import os

import _util

_PS = _util.load(_util.script("parse_session.py"))

TID = "tbg0001"


def _ts(n):
    return f"2026-09-30T10:00:{n:02d}Z"


def _records(tmp, errored_content, errored_command=None, name="Bash", tool_input=None):
    """Launch + notification, errored call (`name` and `tool_input` swap its tool), read."""
    out = _util.output_file(tmp, f"{TID}.output", b"3 failed, 10 passed in 1.0s\n")
    if errored_command is None:
        errored_command = f"O={tmp}; tail -3 $O/{TID}.output; false"
    notification = (
        "<task-notification>\n"
        f"<task-id>{TID}</task-id>\n<tool-use-id>tu1</tool-use-id>\n"
        f"<output-file>{out}</output-file>\n<status>failed</status>\n"
        "<summary>suite failed with exit code 1</summary>\n</task-notification>")
    records = [
        _util.tool_use(_ts(0), "tu1", "Bash", {"command": "pytest -q", "run_in_background": True}),
        _util.tool_result(_ts(1), "tu1", (
            f"Command running in background with ID: {TID}. Output is being "
            f"written to: {out}. You will be notified when it completes.")),
        {"type": "queue-operation", "operation": "enqueue", "timestamp": _ts(2),
         "content": notification},
        _util.tool_use(_ts(3), "tu2", name, tool_input or {"command": errored_command}),
        _util.tool_result(_ts(4), "tu2", errored_content.replace("<OUT>", out)),
        _util.tool_use(_ts(5), "tu3", "Bash", {"command": f"tail -1 {out}"}),
        _util.tool_result(_ts(6), "tu3", "3 failed, 10 passed in 1.0s"),
    ]
    records[4]["message"]["content"][0]["is_error"] = True
    return records


def _report(tmp, errored_content, errored_command=None, **errored_call):
    records = _records(tmp, errored_content, errored_command, **errored_call)
    return _PS.compute_bg_tasks(*_util.linked_events(_PS, tmp, records))


def test_exit_code_result_of_a_shell_call_counts_as_read(tmp):
    for content in (
            "Exit code 1\n3 failed, 10 passed in 1.0s",
            # A bare `Exit code 1` (empty file, no-match grep) still ran.
            "Exit code 1",
            # The missing-file clause only drops the task whose output it names,
            "Exit code 1\n3 failed\ncat: other.txt: No such file or directory",
            # by its whole id: an id that merely contains it is another file.
            f"Exit code 1\n3 failed\ncat: {TID}9.txt: No such file or directory"):
        report = _report(tmp, content)
        assert "read=L4 [" in report, (content, report)


def test_errored_result_that_never_read_the_output_is_not_a_read(tmp):
    out = os.path.join(tmp, f"{TID}.output")
    contents = "Exit code 1\n3 failed, 10 passed in 1.0s"
    for content, command, call in (
            ("PreToolUse:Bash hook error: This command is not allowed", None, {}),
            ("<tool_use_error>Blocked: sleep 45 followed by: cat <OUT> "
             "(Exit code 1 from a prior run)</tool_use_error>", None, {}),
            ("The user doesn't want to proceed with this tool use. The tool use "
             "was rejected.", None, {}),
            ("Exit code 1\n02:17:01\ncat: <OUT>: No such file or directory", None, {}),
            (f"Exit code 1\ntail: cannot open '{TID}.output' for reading: "
             "No such file or directory", None, {}),
            ("Exit code 1\nGet-Content: Cannot find path '<OUT>' because it "
             "does not exist.", f'$t="{tmp}"; Get-Content "$t\\{TID}.output"',
             {"name": "PowerShell"}),
            # Only a shell call's `Exit code N` result ran.
            (contents, None, {"name": "Read", "tool_input": {"file_path": out}}),
            (contents, None, {"name": "TaskOutput", "tool_input": {"task_id": TID}})):
        report = _report(tmp, content, command, **call)
        assert "read=L6 [" in report, (content, report)
