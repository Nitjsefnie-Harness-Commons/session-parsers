"""Suite for where --bg-tasks and --agent-tasks find a task's notification.

A lead transcript records a task notification as a ``queue-operation``
enqueue. A subagent transcript has no queue-operation records at all: its
notification is an ``attachment`` record (``attachment.type:
queued_command``, ``commandMode: task-notification``) whose ``prompt`` holds
the ``<task-notification>`` text. Both reports must find it there, and an
attachment notification is delivery too: the attachment is the notification
entering the conversation.

A lead transcript also carries such attachments (mid-turn delivery) for tasks
its queue-operation records already notify; there the queue-operation record
stays the notification of record and the report is unchanged.

The fixtures run through the real pipeline (``extract_events`` →
``annotate_parallel`` → ``link_pairs`` → ``compute_*``) on JSONL written to the
test's temp dir, so an ingest drop fails here too. Ids and paths are fake.
"""
import json
import os

import _util

_PS = _util.load(_util.script("parse_session.py"))


def _ts(n):
    # Deterministic ascending timestamps: 10:00:00, 10:00:01, ...
    minute, sec = divmod(n, 60)
    return f"2026-11-02T10:{minute:02d}:{sec:02d}Z"


# ---------------------------------------------------------------- fixtures


def _sidechain_prompt():
    return {"type": "user", "isSidechain": True, "timestamp": _ts(0),
            "message": {"role": "user", "content": "run the tests"}}


def _bash_launch(tid, out, tuid="t2"):
    return [
        {"type": "assistant", "isSidechain": True, "timestamp": _ts(1),
         "message": {"role": "assistant", "content": [
             {"type": "tool_use", "id": tuid, "name": "Bash",
              "input": {"command": "make test", "run_in_background": True}}]}},
        {"type": "user", "isSidechain": True, "timestamp": _ts(2),
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": tuid,
              "content": (f"Command running in background with ID: {tid}. "
                          f"Output is being written to: {out}")}]}},
    ]


def _agent_launch(agent_id, out, tuid="t2"):
    return [
        {"type": "assistant", "isSidechain": True, "timestamp": _ts(1),
         "message": {"role": "assistant", "content": [
             {"type": "tool_use", "id": tuid, "name": "Agent",
              "input": {"description": "survey", "prompt": "survey the code",
                        "subagent_type": "Explore",
                        "run_in_background": True}}]}},
        {"type": "user", "isSidechain": True, "timestamp": _ts(2),
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": tuid,
              "content": ("Async agent launched successfully.\n"
                          f"agentId: {agent_id}\noutput_file: {out}")}]}},
    ]


def _notification(tid, out, tuid="t2", summary="Background command \"make test\" "
                  "completed (exit code 0)", extra=""):
    return ("<task-notification>\n"
            f"<task-id>{tid}</task-id>\n"
            f"<tool-use-id>{tuid}</tool-use-id>\n"
            f"<output-file>{out}</output-file>\n"
            "<status>completed</status>\n"
            f"<summary>{summary}</summary>\n"
            f"{extra}"
            "</task-notification>")


def _notification_attachment(text, ts_n=9):
    return {"type": "attachment", "isSidechain": True, "timestamp": _ts(ts_n),
            "attachment": {"type": "queued_command",
                           "commandMode": "task-notification",
                           "origin": {"kind": "task-notification"},
                           "prompt": text}}


def _unrelated_attachment(ts_n=9):
    return {"type": "attachment", "timestamp": _ts(ts_n),
            "attachment": {"type": "hook_success", "content": ""}}


def _queue_op(operation, ts_n, content=None):
    rec = {"type": "queue-operation", "operation": operation,
           "timestamp": _ts(ts_n)}
    if content is not None:
        rec["content"] = content
    return rec


def _read(out, ts_n=10):
    return [
        {"type": "assistant", "timestamp": _ts(ts_n),
         "message": {"role": "assistant", "content": [
             {"type": "tool_use", "id": "t-read", "name": "Read",
              "input": {"file_path": out}}]}},
        {"type": "user", "timestamp": _ts(ts_n + 1),
         "message": {"role": "user", "content": [
             {"type": "tool_result", "tool_use_id": "t-read",
              "content": "ok"}]}},
    ]


def _output_file(tmp, name):
    """An output file that exists, so never-read is not reported as expired."""
    out = os.path.join(tmp, name)
    with open(out, "w", encoding="utf-8") as f:
        f.write("task stdout\n")
    return out


# ---------------------------------------------------------------- plumbing


def _reports(tmp, records):
    path = os.path.join(tmp, "session.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    events, meta = _PS.extract_events(path)
    _PS.annotate_parallel(events)
    _PS.link_pairs(events)
    return (_PS.compute_bg_tasks(events, meta),
            _PS.compute_agent_tasks(events, meta))


# ------------------------------------------------- subagent: --bg-tasks


def test_bg_task_notified_by_attachment_counts_as_notified_and_delivered(tmp):
    out = _output_file(tmp, "bxyz12345.output")
    records = ([_sidechain_prompt()] + _bash_launch("bxyz12345", out)
               + [_notification_attachment(_notification("bxyz12345", out))])

    report, _ = _reports(tmp, records)

    assert "LAUNCHED BUT NEVER NOTIFIED" not in report, report
    assert "notify=L4 [" in report, report
    assert "status=completed" in report, report
    # The attachment delivered the notification: unread is never-read, not in flight.
    assert "1 notified-never-read" in report, report
    assert "0 notified-in-flight" in report, report


def test_bg_task_notified_by_attachment_then_read_is_full(tmp):
    out = _output_file(tmp, "bxyz12345.output")
    records = ([_sidechain_prompt()] + _bash_launch("bxyz12345", out)
               + [_notification_attachment(_notification("bxyz12345", out))]
               + _read(out))

    report, _ = _reports(tmp, records)

    assert "1 full" in report, report
    assert "read=L5 [" in report, report


def test_bg_typed_prompt_quoting_a_notification_is_not_a_notification(tmp):
    """A human message queued mid-turn may paste a notification; it notifies nothing."""
    out = _output_file(tmp, "bxyz12345.output")
    typed = _notification_attachment(
        "look at this:\n" + _notification("bxyz12345", out))
    typed["attachment"].update(commandMode="prompt", origin={"kind": "human"})
    records = [_sidechain_prompt()] + _bash_launch("bxyz12345", out) + [typed]

    report, _ = _reports(tmp, records)

    assert "1 launched-never-notified" in report, report
    assert "notify=" not in report, report


def test_bg_monitor_event_attachment_is_not_a_notification(tmp):
    out = _output_file(tmp, "bxyz12345.output")
    text = _notification("bxyz12345", out, summary="Monitor event: line 3")
    records = ([_sidechain_prompt()] + _bash_launch("bxyz12345", out)
               + [_notification_attachment(text)])

    report, _ = _reports(tmp, records)

    assert "1 launched-never-notified" in report, report


# ---------------------------------------------- subagent: --agent-tasks


def test_agent_notified_by_attachment_with_result_is_delivered(tmp):
    out = os.path.join(tmp, "a0f1e2d3.output")
    text = _notification("a0f1e2d3", out, summary="Agent \"survey\" completed",
                         extra="<result>\n final answer \n</result>\n")
    records = ([_sidechain_prompt()] + _agent_launch("a0f1e2d3", out)
               + [_notification_attachment(text)])

    _, report = _reports(tmp, records)

    assert "notified L4 [" in report, report
    assert "status=completed" in report, report
    assert "result delivered in notification (12 chars)" in report, report
    assert "never read" not in report, report
    assert "(no completion notification found)" not in report, report


def test_agent_notified_by_attachment_without_result_is_never_read(tmp):
    out = os.path.join(tmp, "a0f1e2d3.output")
    text = _notification("a0f1e2d3", out, summary="Agent \"survey\" completed")
    records = ([_sidechain_prompt()] + _agent_launch("a0f1e2d3", out)
               + [_notification_attachment(text)])

    _, report = _reports(tmp, records)

    assert "notified L4 [" in report, report
    assert "(output file never read)" in report, report


# ------------------------------------------------------------------ lead


def _lead_records(tmp, closing_op, attachment):
    """Launches of one bg command and one bg agent, each enqueued at once, a
    mid-turn attachment per task at the next line, then `closing_op`."""
    out = _output_file(tmp, "bxyz12345.output")
    agent_out = os.path.join(tmp, "a0f1e2d3.output")
    bash_text = _notification("bxyz12345", out)
    agent_text = _notification("a0f1e2d3", agent_out, tuid="t-agent",
                               summary="Agent \"survey\" completed",
                               extra="<result>final answer</result>\n")
    records = _bash_launch("bxyz12345", out) + _agent_launch(
        "a0f1e2d3", agent_out, tuid="t-agent")
    for rec in records:
        rec.pop("isSidechain")
    for n, text in ((5, bash_text), (7, agent_text)):
        records.append(_queue_op("enqueue", n, text))
        if attachment:
            att = _notification_attachment(text, ts_n=n + 1)
            att.pop("isSidechain")
            records.append(att)
        else:
            records.append(_unrelated_attachment(ts_n=n + 1))
    records.append(closing_op)
    return records


def test_lead_mid_turn_attachment_leaves_the_reports_unchanged(tmp):
    # A dequeue delivers the first enqueue; a late remove (gap > 1s) none.
    for closing in (_queue_op("dequeue", 20), _queue_op("remove", 20)):
        with_att = _reports(tmp, _lead_records(tmp, closing, attachment=True))
        without = _reports(tmp, _lead_records(tmp, closing, attachment=False))

        assert with_att == without, (with_att, without)
        bg_report, agent_report = with_att
        # The queue-operation enqueue (L5, L7) stays the notification of record.
        assert "notify=L5 [" in bg_report, bg_report
        assert "notified L7 [" in agent_report, agent_report


def test_lead_mid_turn_attachment_does_not_deliver_an_undequeued_task(tmp):
    bg_report, _ = _reports(
        tmp, _lead_records(tmp, _queue_op("remove", 20), attachment=True))

    assert "1 notified-in-flight" in bg_report, bg_report


def main():
    return _util.runner(_util.collect(globals()), tmp_prefix="tasknotif_")


if __name__ == "__main__":
    raise SystemExit(main())
