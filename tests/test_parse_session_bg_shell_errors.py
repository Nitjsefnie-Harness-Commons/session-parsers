"""Suite for --bg-tasks shell reads whose command exited nonzero.

An ``Exit code N`` shell result ran and is a read; a result that never ran
(hook block, tool_use_error, rejection) or found no output file is not. The
report's ``read=L<n>`` names the crediting call: L4 errored, L6 a clean read.
"""
import json
import os

import _util

_PS = _util.load(_util.script("parse_session.py"))

TID = "tbg0001"


def _ts(n):
    return f"2026-09-30T10:00:{n:02d}Z"


def _tool_use(n, tuid, command, name="Bash", tool_input=None, **extra):
    return {"type": "assistant", "timestamp": _ts(n), "message": {
        "role": "assistant", "content": [
            {"type": "tool_use", "id": tuid, "name": name,
             "input": tool_input or {"command": command, **extra}}]}}


def _tool_result(n, tuid, content, is_error=False):
    return {"type": "user", "timestamp": _ts(n), "message": {
        "role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tuid, "content": content,
             "is_error": is_error}]}}


def _records(tmp, errored_content, errored_command=None, **errored_call):
    """Launch + notification, errored call (`errored_call` swaps its tool), read."""
    out = os.path.join(tmp, f"{TID}.output")
    with open(out, "w", encoding="utf-8") as f:
        f.write("3 failed, 10 passed in 1.0s\n")
    if errored_command is None:
        errored_command = f"O={tmp}; tail -3 $O/{TID}.output; false"
    notification = (
        "<task-notification>\n"
        f"<task-id>{TID}</task-id>\n<tool-use-id>tu1</tool-use-id>\n"
        f"<output-file>{out}</output-file>\n<status>failed</status>\n"
        "<summary>suite failed with exit code 1</summary>\n</task-notification>")
    return [
        _tool_use(0, "tu1", "pytest -q", run_in_background=True),
        _tool_result(1, "tu1", (
            f"Command running in background with ID: {TID}. Output is being "
            f"written to: {out}. You will be notified when it completes.")),
        {"type": "queue-operation", "operation": "enqueue", "timestamp": _ts(2),
         "content": notification},
        _tool_use(3, "tu2", errored_command, **errored_call),
        _tool_result(4, "tu2", errored_content.replace("<OUT>", out), is_error=True),
        _tool_use(5, "tu3", f"tail -1 {out}"),
        _tool_result(6, "tu3", "3 failed, 10 passed in 1.0s"),
    ]


def _report(tmp, errored_content, errored_command=None, **errored_call):
    path = os.path.join(tmp, "session.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in _records(tmp, errored_content, errored_command, **errored_call):
            f.write(json.dumps(r) + "\n")
    events, meta = _PS.extract_events(path)
    _PS.annotate_parallel(events)
    _PS.link_pairs(events)
    return _PS.compute_bg_tasks(events, meta)


def test_exit_code_result_with_contents_counts_as_read(tmp):
    report = _report(tmp, "Exit code 1\n3 failed, 10 passed in 1.0s")
    assert "read=L4 [" in report, report


def test_bare_exit_code_result_counts_as_read(tmp):
    # A bare `Exit code 1` (empty file, no-match grep) still ran against the file.
    report = _report(tmp, "Exit code 1")
    assert "read=L4 [" in report, report


def test_hook_blocked_result_is_not_a_read(tmp):
    report = _report(tmp, "PreToolUse:Bash hook error: This command is not allowed")
    assert "read=L6 [" in report, report


def test_tool_use_error_block_is_not_a_read(tmp):
    report = _report(tmp, (
        "<tool_use_error>Blocked: sleep 45 followed by: cat <OUT> "
        "(Exit code 1 from a prior run)</tool_use_error>"))
    assert "read=L6 [" in report, report


def test_user_rejection_is_not_a_read(tmp):
    report = _report(tmp, (
        "The user doesn't want to proceed with this tool use. The tool use "
        "was rejected."))
    assert "read=L6 [" in report, report


def test_missing_output_file_is_not_a_read(tmp):
    report = _report(
        tmp, "Exit code 1\n02:17:01\ncat: <OUT>: No such file or directory")
    assert "read=L6 [" in report, report


def test_missing_output_named_by_basename_is_not_a_read(tmp):
    report = _report(
        tmp, f"Exit code 1\ntail: cannot open '{TID}.output' for reading: "
             "No such file or directory")
    assert "read=L6 [" in report, report


def test_unrelated_missing_file_does_not_hide_a_read(tmp):
    # The missing-file clause only drops the task whose output it names.
    report = _report(
        tmp, "Exit code 1\n3 failed\ncat: other.txt: No such file or directory")
    assert "read=L4 [" in report, report


def test_errored_read_of_the_output_file_is_not_a_read(tmp):
    # Only a shell call's `Exit code N` result ran.
    out = os.path.join(tmp, f"{TID}.output")
    report = _report(tmp, "Exit code 1\n3 failed, 10 passed in 1.0s",
                     name="Read", tool_input={"file_path": out})
    assert "read=L6 [" in report, report


def test_errored_task_output_is_not_a_read(tmp):
    report = _report(tmp, "Exit code 1\n3 failed, 10 passed in 1.0s",
                     name="TaskOutput", tool_input={"task_id": TID})
    assert "read=L6 [" in report, report


def test_missing_file_phrase_must_name_the_task_by_whole_id(tmp):
    # An id that merely contains this task's id is another file.
    report = _report(
        tmp, f"Exit code 1\n3 failed\ncat: {TID}9.txt: No such file or directory")
    assert "read=L4 [" in report, report


def test_powershell_missing_output_file_is_not_a_read(tmp):
    report = _report(
        tmp, "Exit code 1\nGet-Content: Cannot find path '<OUT>' because it "
             "does not exist.",
        f'$t="{tmp}"; Get-Content "$t\\{TID}.output"', name="PowerShell")
    assert "read=L6 [" in report, report


def main():
    return _util.runner(_util.collect(globals()), tmp_prefix="bgshellerr_")


if __name__ == "__main__":
    raise SystemExit(main())
