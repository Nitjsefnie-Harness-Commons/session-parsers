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


def test_lead_mid_turn_attachment_delivers_but_is_no_second_notification(tmp):
    # A dequeue delivers the first enqueue; a late remove that names no item delivers none.
    dequeue, remove = _queue_op("dequeue", 20), _queue_op("remove", 20)
    without = _reports(tmp, _lead_records(tmp, dequeue, attachment=False))
    # The queue-operation enqueue (L5, L7) stays the notification of record.
    assert "notify=L5 [" in without[0] and "1 notified-never-read" in without[0], without
    assert "notified L7 [" in without[1], without
    for closing in (dequeue, remove):
        assert _reports(tmp, _lead_records(tmp, closing, attachment=True)) == without
    undelivered, _ = _reports(tmp, _lead_records(tmp, remove, attachment=False))
    assert "1 notified-in-flight" in undelivered, undelivered


def _ended(tid, out, code, start=10, tuid="t2"):
    """A lead's record of a command's end: the enqueue, and the removal 12 s later that repeats its text."""
    text = _notification(tid, out, tuid=tuid).replace(">completed<", ">failed<" if code else ">completed<")
    return [_queue_op("enqueue", start, text), _queue_op("remove", start + 12, text)]


def _shell(command, ts_n, tuid="t-look", **extra):
    return [_util.tool_use(_ts(ts_n), tuid, "Bash", {"command": command, **extra}),
            _util.tool_result(_ts(ts_n + 1), tuid, "compiling")]


def test_a_removal_with_the_text_delivers_its_notification_and_takes_only_it_out(tmp):
    out = _util.output_file(tmp, "b1.output")
    first, second = _util.output_file(tmp, "b2.output"), _util.output_file(tmp, "b3.output")
    typed = "and the docs?"
    records = _bash_launch("b1", out) + _ended("b1", out, 0)
    report, _ = _reports(tmp, records)
    assert "1 notified-never-read" in report and "notify=L3 [" in report, report

    records = (_bash_launch("b2", first) + _bash_launch("b3", second, tuid="t3")
               + [_queue_op("enqueue", 3, typed), _queue_op("enqueue", 4, _notification("b2", first)),
                  _queue_op("enqueue", 5, _notification("b3", second, tuid="t3")),
                  _queue_op("remove", 9, typed), _queue_op("dequeue", 10)])
    report, _ = _reports(tmp, records)
    assert "task=b2 " in report.partition("NEVER READ:")[2].partition("IN FLIGHT")[0], report
    assert "task=b3 " in report.partition("IN FLIGHT")[2], report


def test_only_a_look_after_the_end_reads_the_result(tmp):
    out = _util.output_file(tmp, "b1.output")
    launch, end = _bash_launch("b1", out), _ended("b1", out, 1)
    waiter = _shell(f"sleep 60; cat {out}", 5, run_in_background=True)
    waiter[1] = _util.tool_result(_ts(6), "t-look", f"Command running in background with ID: b9. Output is being written to: {out}9")
    waiter_end = _queue_op("enqueue", 40, _notification("b9", f"{out}9", tuid="t-look"))
    killed = [_queue_op(r["operation"], 10, r["content"].replace("failed", "killed")) for r in end]
    running, done = ([_util.tool_use(_ts(5), "t-out", "TaskOutput", {"task_id": "b1"}),
                      _util.tool_result(_ts(6), "t-out", f"<status>{status}</status>")] for status in ("running", "failed"))
    for records, read in (
            (_shell(f"cat {out}", 5) + end, False),
            (end + _shell(f"cat {out}", 11), True),
            (_shell(f"tail -f {out}", 9) + end, True),  # its result came as the command ended
            (waiter + end, False),
            (waiter + end + [waiter_end], True),  # a reader in the background prints when it ends
            (_shell(f"cat {out}", 5) + killed, True),  # a killed command has no result to wait for
            (running + end, False),
            (done + end, True)):
        report, _ = _reports(tmp, launch + records)
        listed = report.partition("FULL LIFECYCLES:")[2].partition("\n\n")[0]
        assert ("task=b1 " in listed) == read, (records, report)


def test_a_command_that_printed_nothing_is_read_in_the_log_it_wrote(tmp):
    log = "cd /srv/work && make test > logs/test.log 2>&1"
    for code, command, look, verdict in (
            (0, log, "true", "1 completed-without-output"),
            (1, log, "true", "1 notified-never-read"),
            (1, log, "tail -40 /srv/work/logs/test.log", "1 full"),
            (1, log, "cd /srv/work; grep -c FAIL logs/test.log", "1 full"),
            (1, log, 'W=/srv/work; cat "$W/logs/test.log"', "1 full"),
            (1, log, "ls /srv/work/logs/test.log", "1 notified-never-read"),
            (1, log, "cat /srv/work/logs/test.log.old /srv/other/test.log", "1 notified-never-read"),
            (1, "make test", "tail -40 /srv/work/logs/test.log", "1 notified-never-read")):
        out = _util.output_file(tmp, "b1.output", f"\n[exited with code {code}]\n".encode())
        launch = _bash_launch("b1", out)
        launch[0]["message"]["content"][0]["input"]["command"] = command
        report, _ = _reports(tmp, launch + _ended("b1", out, code) + _shell(look, 30))
        assert verdict in report, (code, command, look, report)
        assert "never-read" in verdict or "NEVER READ:" not in report, report
        report, _ = _reports(tmp, launch + _shell(look, 5) + _ended("b1", out, code))
        assert "0 full" in report, report  # the same look before the command ended

    out = _util.output_file(tmp, "b1.output", b"\n[exited with code 1]\n")
    launch[0]["message"]["content"][0]["input"]["command"] = log
    for tool, given in (("Read", {"file_path": "/srv/work/logs/test.log"}),
                        ("Grep", {"path": "/srv/work/logs/test.log", "output_mode": "content"})):
        look = [_util.tool_use(_ts(30), "t-look", tool, given), _util.tool_result(_ts(31), "t-look", "2 failed")]
        report, _ = _reports(tmp, launch + _ended("b1", out, 1) + look)
        assert "1 full" in report, (tool, report)


def test_stats_counts_a_notification_removed_from_the_queue_once(tmp):
    out = os.path.join(tmp, "b1.output")
    stats = _PS.compute_stats(*_util.linked_events(_PS, tmp, _ended("b1", out, 0)))
    assert [line.split() for line in stats.splitlines() if line.startswith("  ")] == [
        ["enqueue", "1"], ["remove", "1"], ["--", "task-notification", "statuses", "--"], ["completed", "1"]], stats
