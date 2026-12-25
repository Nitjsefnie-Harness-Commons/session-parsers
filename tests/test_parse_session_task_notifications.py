"""Suite for where --bg-tasks and --agent-tasks find a task's notification.

A lead records one as a ``queue-operation`` enqueue; a subagent as a
``task-notification`` ``queued_command`` attachment, which is delivery too. A
lead's own such attachments leave its reports unchanged. A ``TaskStop`` call
notifies the task it stops.
"""
import os

import _util

_PS = _util.load(_util.script("parse_session.py"))


def _ts(n):
    minute, sec = divmod(n, 60)
    return f"2026-11-02T10:{minute:02d}:{sec:02d}Z"


# ---------------------------------------------------------------- fixtures


def _sidechain_prompt():
    return {"type": "user", "isSidechain": True, "timestamp": _ts(0),
            "message": {"role": "user", "content": "run the tests"}}


def _bash_launch(tid, out, tuid="t2"):
    return [
        _util.tool_use(_ts(1), tuid, "Bash", {
            "command": "make test", "run_in_background": True}, isSidechain=True),
        _util.tool_result(_ts(2), tuid, (
            f"Command running in background with ID: {tid}. "
            f"Output is being written to: {out}"), isSidechain=True),
    ]


def _agent_launch(agent_id, out, tuid="t2", flag=True, answer=None):
    """An Agent call and its result; a `flag` of None omits `run_in_background`."""
    asked = {} if flag is None else {"run_in_background": flag}
    return [
        _util.tool_use(_ts(1), tuid, "Agent", {
            "description": "survey", "prompt": "survey the code",
            "subagent_type": "Explore", **asked}, isSidechain=True),
        _util.tool_result(_ts(2), tuid, answer or (
            "Async agent launched successfully.\n"
            f"agentId: {agent_id}\noutput_file: {out}"), isSidechain=True),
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
    return [_util.tool_use(_ts(ts_n), "t-read", "Read", {"file_path": out}),
            _util.tool_result(_ts(ts_n + 1), "t-read", "ok")]


# ---------------------------------------------------------------- plumbing


def _reports(tmp, records):
    events, meta = _util.linked_events(_PS, tmp, records)
    return (_PS.compute_bg_tasks(events, meta),
            _PS.compute_agent_tasks(events, meta))


# ------------------------------------------------- subagent: --bg-tasks


def test_bg_task_notified_by_attachment_counts_as_notified_delivered_and_read(tmp):
    out = _util.output_file(tmp, "bxyz12345.output")
    records = ([_sidechain_prompt()] + _bash_launch("bxyz12345", out)
               + [_notification_attachment(_notification("bxyz12345", out))])

    report, _ = _reports(tmp, records)

    assert "LAUNCHED BUT NEVER NOTIFIED" not in report, report
    assert "notify=L4 [" in report, report
    assert "status=completed" in report, report
    # The attachment delivered the notification: unread is never-read, not in flight.
    assert "1 notified-never-read" in report, report
    assert "0 notified-in-flight" in report, report

    report, _ = _reports(tmp, records + _read(out))
    assert "1 full" in report, report
    assert "read=L5 [" in report, report


def test_bg_typed_prompt_quoting_a_notification_is_not_a_notification(tmp):
    """A human message queued mid-turn may paste a notification; it notifies nothing."""
    out = _util.output_file(tmp, "bxyz12345.output")
    typed = _notification_attachment(
        "look at this:\n" + _notification("bxyz12345", out))
    typed["attachment"].update(commandMode="prompt", origin={"kind": "human"})
    records = [_sidechain_prompt()] + _bash_launch("bxyz12345", out) + [typed]

    report, _ = _reports(tmp, records)

    assert "1 launched-never-notified" in report, report
    assert "notify=" not in report, report


def test_bg_monitor_event_attachment_is_not_a_notification(tmp):
    out = _util.output_file(tmp, "bxyz12345.output")
    text = _notification("bxyz12345", out, summary="Monitor event: line 3")
    records = ([_sidechain_prompt()] + _bash_launch("bxyz12345", out)
               + [_notification_attachment(text)])

    report, _ = _reports(tmp, records)

    assert "1 launched-never-notified" in report, report


# --------------------------------------------- TaskStop: --bg-tasks


def _stop(tid):
    return _util.tool_use(_ts(3), "t-stop", "TaskStop", {"task_id": tid})


def test_bg_task_stopped_before_any_output_has_nothing_to_read(tmp):
    for content in (b"\n[killed]\n", b"", b" \n\n"):
        out = _util.output_file(tmp, "b1.output", content)
        report, _ = _reports(tmp, _bash_launch("b1", out) + [_stop("b1")])

        assert "Totals: 1 tasks" in report, (content, report)
        assert "1 stopped-without-output" in report, (content, report)
        assert "0 notified-never-read" in report, (content, report)
        assert "NOTIFIED BUT NEVER READ:" not in report, (content, report)
        listed = report.partition("STOPPED WITHOUT OUTPUT (nothing to read):\n")[2]
        assert listed.startswith("  task=b1 "), (content, report)
        assert "status=stopped\n    summary: Stopped by agent" in listed, (content, report)


def test_bg_stopped_task_with_output_or_no_readable_file_is_never_read(tmp):
    unreadable = os.path.join(tmp, "dir.output")
    os.mkdir(unreadable)
    # "" is a launch whose result names no output path.
    for out in (_util.output_file(tmp, "b1.output", b"\xff rows\n\n[killed]\n"), unreadable, ""):
        report, _ = _reports(tmp, _bash_launch("b1", out) + [_stop("b1")])

        assert "1 notified-never-read" in report, (out, report)
        assert "0 stopped-without-output" in report, (out, report)


def test_bg_failed_task_stop_leaves_the_task_launched(tmp):
    refused = _util.tool_result(_ts(4), "t-stop", "PreToolUse:TaskStop hook error: not allowed")
    refused["message"]["content"][0]["is_error"] = True
    out = _util.output_file(tmp, "b1.output", b"")
    report, _ = _reports(tmp, _bash_launch("b1", out) + [_stop("b1"), refused])

    for count in ("1 launched-never-notified", "0 notified-never-read", "0 stopped-without-output"):
        assert count in report, report
    assert "status=stopped" not in report and "Stopped by agent" not in report, report


def test_bg_stopped_status_from_the_harness_is_not_an_agent_stop(tmp):
    """The harness notifies ``stopped`` for a command lost with its previous session."""
    out = _util.output_file(tmp, "b1.output", b"")
    lost = _notification("b1", out).replace(">completed<", ">stopped<")
    report, _ = _reports(tmp, _bash_launch("b1", out) + [_notification_attachment(lost)])

    assert "status=stopped" in report, report
    assert "1 notified-never-read" in report, report
    assert "0 stopped-without-output" in report, report


def test_bg_stopped_without_output_precedes_never_read(tmp):
    """A Stop hook takes every ``task=`` after the never-read header as unread."""
    silent = _util.output_file(tmp, "b1.output", b"\n[killed]\n")
    unread = _util.output_file(tmp, "b2.output")
    notified = _notification_attachment(_notification("b2", unread, tuid="t3"))
    report, _ = _reports(tmp, _bash_launch("b1", silent)
                         + _bash_launch("b2", unread, tuid="t3") + [_stop("b1"), notified])

    before, _, after = report.partition("NOTIFIED BUT NEVER READ:")
    assert "STOPPED WITHOUT OUTPUT (nothing to read):\n  task=b1 " in before, report
    assert "task=b2 " in after and "task=b1 " not in after, report


# ---------------------------------------------- subagent: --agent-tasks


def test_agent_notified_by_attachment_is_delivered_by_its_result(tmp):
    out = os.path.join(tmp, "a0f1e2d3.output")
    for extra in ("<result>\n final answer \n</result>\n", ""):
        text = _notification("a0f1e2d3", out, summary="Agent \"survey\" completed",
                             extra=extra)
        records = ([_sidechain_prompt()] + _agent_launch("a0f1e2d3", out)
                   + [_notification_attachment(text)])

        _, report = _reports(tmp, records)

        assert "notified L4 [" in report, report
        if not extra:
            assert "(output file never read)" in report, report
            continue
        assert "status=completed" in report, report
        assert "result delivered in notification (12 chars)" in report, report
        assert "never read" not in report, report
        assert "(no completion notification found)" not in report, report


def test_agent_launch_acknowledgement_or_a_true_flag_makes_the_call_background(tmp):
    out = os.path.join(tmp, "a1.output")
    done = _notification_attachment(_notification("a1", out))
    for flag, answer in ((None, None), (False, None), (True, None), (True, "agentId: a1")):
        records = _agent_launch("a1", out, flag=flag, answer=answer)
        _, report = _reports(tmp, records)
        assert "] bg  type=Explore" in report, (flag, answer, report)
        assert "(no completion notification found)" in report, (flag, answer, report)
        assert "status=" not in report, (flag, answer, report)
        _, report = _reports(tmp, records + [done])
        assert "] bg  type=Explore" in report, (flag, answer, report)
        assert "notified L3 [" in report and "status=completed" in report, (flag, answer, report)
        linked = _util.linked_events(_PS, tmp, records)
        assert "(model=(default), bg, " in _PS.compute_stats(*linked), (flag, answer)
        assert ", bg=True, " in _PS.format_event(linked[0][0]), (flag, answer)

    for flag in (None, False):
        _, report = _reports(tmp, _agent_launch("a1", out, flag=flag, answer="survey done"))
        assert "] FG  type=Explore" in report, (flag, report)
        assert "status=completed" in report and "duration=1.0s" in report, (flag, report)
        assert "(FG result, 11 chars)" in report, (flag, report)


# ------------------------------------------------------------------ lead


def _lead_records(tmp, closing_op, attachment):
    """A bg command and agent, each enqueued, an optional attachment each, `closing_op`."""
    out = _util.output_file(tmp, "bxyz12345.output")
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
