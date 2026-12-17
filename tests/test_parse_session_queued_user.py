"""Suite for human messages typed while the agent is mid-turn.

Claude Code records such a message as an ``attachment`` record whose
``attachment.type`` is ``queued_command`` with ``origin.kind: human`` and
``commandMode: prompt``; the text is ``attachment.prompt``. It is the user's
words, so --user, --conversation and --timeline show it as a USER message at
its own line and timestamp. Other queued_command attachments (a peer's message,
a task notification, a record with no origin) are not the user's words and stay
out, and the modes that count or time user messages keep their output.

Fixtures are synthetic JSONL written into the temp dir each test is handed.
"""
import contextlib
import io
import json
import os
import sys

import _util

_PS = _util.load(_util.script("parse_session.py"))

TS = "2026-11-05T02:00:{:02d}.000Z"


def _user_rec(uuid, text, second):
    return {"type": "user", "uuid": uuid, "timestamp": TS.format(second),
            "message": {"role": "user", "content": text}}


def _asst_rec(uuid, text, second):
    return {"type": "assistant", "uuid": uuid, "timestamp": TS.format(second),
            "requestId": f"req-{uuid}",
            "message": {"role": "assistant", "id": f"m-{uuid}",
                        "model": "claude-x",
                        "content": [{"type": "text", "text": text}]}}


def _queued(uuid, second, prompt, origin, mode="prompt", **extra):
    att = {"type": "queued_command", "prompt": prompt, "commandMode": mode,
           "timestamp": TS.format(second)}
    if origin is not None:
        att["origin"] = {"kind": origin}
    att.update(extra)
    return {"type": "attachment", "uuid": uuid, "timestamp": TS.format(second),
            "attachment": att}


def _human(uuid, second, prompt):
    return _queued(uuid, second, prompt, "human", humanTurn=True)


def _write(tmp, records, name="session.jsonl"):
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path


def _run(tmp, argv):
    """Run main() on argv; return stdout. HOME is redirected into tmp."""
    keys = ("HOME", "USERPROFILE")
    saved_argv = sys.argv
    saved_home = {k: os.environ.get(k) for k in keys}
    out = io.StringIO()
    try:
        sys.argv = ["parse_session.py"] + list(argv)
        for k in keys:
            os.environ[k] = tmp
        with contextlib.redirect_stdout(out):
            try:
                _PS.main()
            except SystemExit as exc:
                assert exc.code in (None, 0), exc.code
    finally:
        sys.argv = saved_argv
        for k, v in saved_home.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return out.getvalue()


def _issue_fixture(tmp):
    return _write(tmp, [
        _user_rec("u1", "start the task", 0),
        _human("a1", 5, "actually stop after the current step"),
    ])


def _mixed_fixture(tmp):
    return _write(tmp, [
        _user_rec("u1", "start the task", 0),
        _asst_rec("s1", "working", 2),
        _human("a1", 5, "actually stop after the current step"),
        _queued("a2", 6, "peer says hello", "peer", isMeta=True),
        _queued("a3", 7, "<task-notification>done</task-notification>",
                "task-notification", mode="task-notification"),
        _queued("a4", 8, "<task-notification>done too</task-notification>",
                None, mode="task-notification"),
        _asst_rec("s2", "stopping", 9),
        _queued("a5", 10, "typed as a shell command", "human", mode="bash",
                humanTurn=True),
    ])


def test_user_mode_shows_a_human_queued_message(tmp):
    out = _run(tmp, [_issue_fixture(tmp), "--user"])
    assert out.splitlines() == [
        "L1    [2026-11-05 02:00:00] USER: start the task",
        "L2    [2026-11-05 02:00:05] USER: actually stop after the current step",
    ], out


def test_conversation_mode_shows_a_human_queued_message(tmp):
    path = _write(tmp, [
        _user_rec("u1", "start the task", 0),
        _asst_rec("s1", "working", 2),
        _human("a1", 5, "actually stop after the current step"),
        _asst_rec("s2", "stopping", 9),
    ])
    out = _run(tmp, [path, "--conversation"])
    assert out.splitlines() == [
        "L1    [2026-11-05 02:00:00] USER: start the task",
        "L2    [2026-11-05 02:00:02] ASSISTANT: working",
        "L3    [2026-11-05 02:00:05] USER: actually stop after the current step",
        "L4    [2026-11-05 02:00:09] ASSISTANT: stopping",
    ], out


def test_timeline_shows_a_human_queued_message(tmp):
    out = _run(tmp, [_issue_fixture(tmp), "--timeline"])
    assert "L2    [2026-11-05 02:00:05] USER" in out, out
    assert "actually stop after the current step" in out, out
    assert out.rstrip().endswith("2 events"), out


def test_timeline_keeps_the_usual_preview_length(tmp):
    long_prompt = "x" * 120
    path = _write(tmp, [_user_rec("u1", "y" * 120, 0),
                        _human("a1", 5, long_prompt)])
    out = _run(tmp, [path, "--timeline"])
    assert f"USER                 {'x' * 80}..." in out, out
    assert f"USER                 {'y' * 80}..." in out, out


def test_peer_task_notification_and_originless_queued_stay_out(tmp):
    path = _mixed_fixture(tmp)
    for mode in ("--user", "--conversation", "--timeline"):
        out = _run(tmp, [path, mode])
        assert "peer says hello" not in out, (mode, out)
        assert "task-notification" not in out, (mode, out)
        assert "done too" not in out, (mode, out)
        assert "shell command" not in out, (mode, out)
        assert "actually stop after the current step" in out, (mode, out)


def test_a_non_dict_origin_is_skipped(tmp):
    bad_origin = _queued("a1", 3, "origin is a string", None)
    bad_origin["attachment"]["origin"] = "human"
    path = _write(tmp, [_user_rec("u1", "start the task", 0), bad_origin,
                        _human("a3", 5, "still shown")])
    for mode in ("--user", "--conversation", "--timeline"):
        out = _run(tmp, [path, mode])
        assert "origin is a string" not in out, (mode, out)
        assert "still shown" in out, (mode, out)


def test_range_applies_to_the_queued_rows(tmp):
    path = _mixed_fixture(tmp)
    out = _run(tmp, [path, "--user", "--range", "1-2"])
    assert "actually stop" not in out and "start the task" in out, out
    out = _run(tmp, [path, "--user", "--range", "3-3"])
    assert out.splitlines() == [
        "L3    [2026-11-05 02:00:05] USER: actually stop after the current step",
    ], out


def test_grep_filters_the_queued_rows(tmp):
    path = _mixed_fixture(tmp)
    out = _run(tmp, [path, "--user", "--grep", "stop after"])
    assert out.splitlines() == [
        "L3    [2026-11-05 02:00:05] USER: actually stop after the current step",
    ], out


def test_stats_user_msgs_ignores_the_queued_message(tmp):
    with_queued = _run(tmp, [_issue_fixture(tmp), "--stats"])
    plain = _write(tmp, [_user_rec("u1", "start the task", 0)], "plain.jsonl")
    without = _run(tmp, [plain, "--stats"])
    row = [ln for ln in with_queued.splitlines() if "User msgs" in ln]
    assert row and row == [ln for ln in without.splitlines()
                           if "User msgs" in ln], with_queued


def test_folder_mode_orders_the_queued_row_by_timestamp(tmp):
    folder = os.path.join(tmp, "corpus")
    os.makedirs(folder)
    _write(folder, [_user_rec("u1", "first", 0), _user_rec("u2", "third", 9)],
           "a.jsonl")
    # b's queued row is line 3 at :05 while a's "third" is line 2 at :09, so a
    # line-ordered merge would put "third" first.
    _write(folder, [_asst_rec("s1", "one", 1), _asst_rec("s2", "two", 2),
                    _human("a1", 5, "second")], "b.jsonl")
    out = _run(tmp, [folder, "--user", "--with-source"])
    assert [ln.split("USER: ")[1] for ln in out.splitlines()] == [
        "first", "second", "third"], out
    assert "<b> [2026-11-05 02:00:05] USER: second" in out, out


def test_one_file_folder_keeps_the_timestamp_order_of_its_rows(tmp):
    folder = os.path.join(tmp, "corpus")
    os.makedirs(folder)
    # The folder loader sorts by timestamp, so these lines are out of line
    # order; a queued message must not switch the rows to line order.
    _write(folder, [_user_rec("u1", "later", 9), _user_rec("u2", "earlier", 1),
                    _human("a1", 5, "second")], "only.jsonl")
    out = _run(tmp, [folder, "--user"])
    assert [ln.split("USER: ")[1] for ln in out.splitlines()] == [
        "earlier", "second", "later"], out


def main():
    return _util.runner(_util.collect(globals()), tmp_prefix="queueduser_")


if __name__ == "__main__":
    raise SystemExit(main())
