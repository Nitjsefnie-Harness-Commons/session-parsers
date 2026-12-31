"""Suite for the harness-delivered background-task reads.

A completion carrying its output INLINE is a read: a ``GetTask`` result, or a
``taskDelivery`` on a task-notification ``user`` record or a ``queued_command``
attachment, with ``status: completed`` and non-empty ``result.content``,
whatever ``result.isError`` says. Fixtures run through the real pipeline, so
an ingest drop fails here too.
"""
import json

import pytest

import _util

_PS = _util.load(_util.script("parse_session.py"))

T0 = "2026-09-30T10:00:00Z"


def _ts(n):
    minute, sec = divmod(n, 60)
    return f"2026-09-30T10:{minute:02d}:{sec:02d}Z"


def _launch_pair(tid, out, tuid="tu-launch"):
    """Assistant Bash tool_use + its 'running in background' tool_result."""
    return [
        _util.tool_use(_ts(0), tuid, "Bash",
                       {"command": "echo bg-output", "run_in_background": True}),
        _util.tool_result(_ts(1), tuid, (
            f"Command running in background with ID: {tid}\nOutput is being "
            f"written to: {out}. You will be notified when it finishes.")),
    ]


def _enqueue(tid, out):
    return {"type": "queue-operation", "operation": "enqueue", "timestamp": _ts(2),
            "content": ("<task-notification>\n"
                        f"<task-id>{tid}</task-id>\n"
                        "<status>completed</status>\n"
                        f"<output-file>{out}</output-file>\n"
                        "<summary>task finished</summary>")}


def _dequeue(ts_n=5):
    return {"type": "queue-operation", "operation": "dequeue", "timestamp": _ts(ts_n),
            "content": "<task-notification>"}


def _task_delivery(tid, status="completed", text="success deadbeef",
                   is_error=False, include_result=True):
    td = {"taskId": tid, "status": status,
          "createdAt": T0, "lastUpdatedAt": T0,
          "statusMessage": "Exited with code 1." if is_error else "Exited with code 0."}
    if include_result:
        td["result"] = {"isError": is_error,
                        "content": [{"type": "text", "text": text}]}
    return td


def _gettask_call_pair(tid, status="completed", text="success deadbeef",
                       is_error=False, include_result=True, tuid="tu-gettask"):
    """GetTask tool_use + its result: ``toolUseResult`` and its JSON as content."""
    tur = _task_delivery(tid, status=status, text=text, is_error=is_error,
                         include_result=include_result)
    return [_util.tool_use(_ts(3), tuid, "GetTask", {"taskId": tid}),
            _util.tool_result(_ts(4), tuid, json.dumps(tur), toolUseResult=tur)]


def _taskdelivery_user_record(td, tid, out):
    return {"type": "user", "timestamp": _ts(3),
            "origin": {"kind": "task-notification", "producer": "session-task"},
            "turnOrigin": "task_notification",
            "taskDelivery": td,
            "message": {"role": "user", "content":
                        ("<task-notification>\n"
                         f"<task-id>{tid}</task-id>\n"
                         "<tool-use-id>tu-launch</tool-use-id>\n"
                         f"<output-file>{out}</output-file>\n"
                         "<status>completed</status>\n"
                         "<summary>task finished</summary>")}}


def _taskdelivery_attachment_record(td):
    return {"type": "attachment", "timestamp": _ts(3),
            "attachment": {"type": "queued_command", "taskDelivery": td}}


def _report(tmp, records):
    return _PS.compute_bg_tasks(*_util.linked_events(_PS, tmp, records))


def _scenario(tmp, read_record_builder=None):
    """The --bg-tasks report of launch -> enqueue -> (optional) read."""
    tid = "bt383aa1"
    out = _util.output_file(tmp, f"{tid}.output")
    records = _launch_pair(tid, out)
    records.append(_enqueue(tid, out))
    if read_record_builder is not None:
        records.extend(read_record_builder(tid, out))
    records.append(_dequeue())
    return _report(tmp, records)


# ---------------------------------------------------------------- tests


_SHAPES = {
    "gettask": lambda tid, out, td: _gettask_call_pair(tid, text=td["result"]["content"][0]["text"], is_error=td["result"]["isError"]),
    "user record": lambda tid, out, td: [_taskdelivery_user_record(td, tid, out)],
    "attachment": lambda tid, out, td: [_taskdelivery_attachment_record(td)],
}


@pytest.mark.parametrize("shape", _SHAPES)
def test_a_completion_that_carries_its_output_counts_as_read(tmp, shape):
    def report(**delivery):
        return _scenario(tmp, lambda tid, out: _SHAPES[shape](tid, out, _task_delivery(tid, **delivery)))

    for is_error in (False, True):  # a nonzero exit's content was still read
        read = report(is_error=is_error)
        assert "NOTIFIED BUT NEVER READ:" not in read, read
        assert "1 full" in read, read
        assert "read=L4 [" in read, read
    assert "1 notified-never-read" in report(text=""), "empty content is no read"


def test_gettask_working_status_is_not_a_read(tmp):
    # status=working results carry no `result` at all: nothing read yet.
    report = _scenario(
        tmp, lambda tid, out: _gettask_call_pair(tid, status="working",
                                                 include_result=False))
    assert "1 notified-never-read" in report, report
    assert "NOTIFIED BUT NEVER READ:" in report, report


def test_delivery_cited_over_later_redundant_file_read(tmp):
    tid = "bt383aa5"
    out = _util.output_file(tmp, f"{tid}.output")
    records = _launch_pair(tid, out)
    records.append(_enqueue(tid, out))
    records.append(_taskdelivery_user_record(_task_delivery(tid), tid, out))
    records.append(_util.tool_use(_ts(6), "tu-read", "Read", {"file_path": out}))
    records.append(_util.tool_result(_ts(7), "tu-read", "task stdout"))
    report = _report(tmp, records)
    assert "1 full" in report, report
    assert "read=L4 [" in report, report
    assert "read=L6" not in report, report


def test_a_blocked_gettask_is_not_a_read(tmp):
    tid = "bt383aa3"
    out = _util.output_file(tmp, f"{tid}.output")
    blocked = _gettask_call_pair(tid, is_error=True)
    blocked[1]["message"]["content"][0]["is_error"] = True
    records = _launch_pair(tid, out) + [_enqueue(tid, out)] + blocked + \
        [_dequeue()]
    report = _report(tmp, records)
    assert "1 notified-never-read" in report, report
