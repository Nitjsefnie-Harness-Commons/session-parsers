"""Suite for parse_session.py's outermost layer: filters, rulecheck, branch
analysis and the command line itself.

These fail quietly (a shorter report, a clean rulecheck), so assertions are on
the values produced. Fixtures are synthetic; `main()` runs with HOME redirected
into the test's temp dir, since it resolves a bare session ID against ~/.claude.
"""

# The leading-underscore helpers ARE the units here: naming them is the point.
# pylint: disable=protected-access
import argparse
import contextlib
import io
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import _util

_PS = _util.load(_util.script("parse_session.py"))

TS = "2026-07-30T12:00:{:02d}Z"


# --- event builders (the shapes extract_events emits) -----------------------

def _call(tool="Bash", line=1, second=1, **inp):
    return {"type": "tool_call", "tool_name": tool, "ts": TS.format(second),
            "line": line, "tool_use_id": f"tu{line}", "tool_input": dict(inp),
            "paired_result": {}, "src": "/corpus/a.jsonl"}


def _text(detail, line=1, second=1):
    return {"type": "assistant_text", "ts": TS.format(second), "line": line,
            "detail": detail}


def _user(detail, line=1, second=1):
    return {"type": "user_message", "ts": TS.format(second), "line": line,
            "detail": detail}


def _res(line=1, second=1, paired_call=None, detail="ok"):
    e = {"type": "tool_result", "ts": TS.format(second), "line": line,
         "detail": detail, "is_error": False}
    if paired_call is not None:
        e["paired_call"] = paired_call
    return e


def _at(ts, line=1):
    """A minimal event carrying only what the time filter looks at."""
    return {"type": "user_message", "ts": ts, "line": line, "detail": "x"}


def _lines(events):
    return [e["line"] for e in events]


# --- namespace builder ------------------------------------------------------

def _ns(**over):
    """An args namespace, built from the parser's own flag tuples, all off."""
    fields = dict.fromkeys(_PS._MODE_FLAG_NAMES, False)
    fields.update(dict.fromkeys(_PS._TYPE_FILTER_NAMES, False))
    fields.update(dict.fromkeys(
        ("cheat_sheet", "version", "full", "verbose", "with_source", "timing",
         "find_linegrep"), False))
    fields.update(dict.fromkeys(
        ("jsonl", "tool", "path", "range", "after", "before", "grep",
         "line_grep", "output", "hook_event", "reply_latency_word"), None))
    fields.update(over)
    return argparse.Namespace(**fields)


# --- JSONL record builders --------------------------------------------------

def _write_jsonl(tmp, name, records):
    """Write `records` (dicts, or raw strings verbatim) as one compact JSONL.

    Compact, as find_linegrep's probes match the exact bytes `"type":"user"`.
    """
    path = os.path.join(tmp, name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec if isinstance(rec, str)
                     else json.dumps(rec, separators=(",", ":")))
            fh.write("\n")
    return path


def _user_rec(uuid, parent, text, second=1, **extra):
    rec = {"type": "user", "uuid": uuid, "parentUuid": parent,
           "timestamp": TS.format(second),
           "message": {"role": "user", "content": text}}
    rec.update(extra)
    return rec


def _asst_rec(uuid, parent, msg_id, blocks, second=2, usage=None, **extra):
    msg = {"role": "assistant", "id": msg_id, "model": "claude-x",
           "content": blocks}
    if usage is not None:
        msg["usage"] = usage
    rec = {"type": "assistant", "uuid": uuid, "parentUuid": parent,
           "timestamp": TS.format(second), "requestId": f"req-{uuid}",
           "message": msg}
    rec.update(extra)
    return rec


def _result_rec(uuid, parent, tool_use_id, second=3):
    return {"type": "user", "uuid": uuid, "parentUuid": parent,
            "timestamp": TS.format(second),
            "message": {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": tool_use_id,
                "content": "ok"}]}}


def _simple_session(tmp, name="session.jsonl"):
    """One user turn, one assistant turn with a Bash call, one result."""
    return _write_jsonl(tmp, name, [
        _user_rec("u0", None, "list the files", 1),
        _asst_rec("a1", "u0", "m1", [
            {"type": "text", "text": "running it"},
            {"type": "tool_use", "id": "t1", "name": "Bash",
             "input": {"command": "echo alpha"}},
        ], 2, usage={"input_tokens": 10, "output_tokens": 5,
                     "cache_creation_input_tokens": 3,
                     "cache_read_input_tokens": 7}),
        _result_rec("r1", "a1", "t1", 3),
    ])


# --- main() driver ----------------------------------------------------------

def _run_main(tmp, argv):
    """Call main() with argv and HOME/USERPROFILE in tmp, restoring both after.

    Returns (exit_code, stdout, stderr); exit_code is None without sys.exit.
    """
    home_keys = ("HOME", "USERPROFILE")
    saved_argv = sys.argv
    saved_home = {k: os.environ.get(k) for k in home_keys}
    out, err = io.StringIO(), io.StringIO()
    code = None
    try:
        sys.argv = ["parse_session.py"] + list(argv)
        for key in home_keys:
            os.environ[key] = tmp
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                _PS.main()
            except SystemExit as exc:
                code = exc.code
    finally:
        sys.argv = saved_argv
        for key, value in saved_home.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return code, out.getvalue(), err.getvalue()


# --- filter_by_path ---------------------------------------------------------

def test_filter_by_path_matches_file_path_command_and_path_fields(tmp):
    # Case-insensitive: a Read of Alpha.py must not be invisible to `--path alpha`.
    for tool, field, value, other, pattern in (
            ("Read", "file_path", "/repo/Alpha.py", "/repo/gamma.py", "alpha"),
            ("Bash", "command", "grep beta /repo/x", "echo done", "beta"),
            ("Glob", "path", "/repo/delta", "/repo/other", "delta")):
        events = [_call(tool, line=1, **{field: value}),
                  _call(tool, line=2, **{field: other})]
        kept = _PS.filter_by_path(events, pattern)
        assert _lines(kept) == [1], (tool, _lines(kept))


def test_filter_by_path_keeps_a_result_paired_to_a_matching_call(tmp):
    """A result carries no path of its own -- only its call does."""
    match = _res(line=2, paired_call={"tool_input": {"file_path": "/r/hit.py"}})
    other = _res(line=3, paired_call={"tool_input": {"file_path": "/r/miss.py"}})
    bare = _res(line=4)

    kept = _PS.filter_by_path([match, other, bare], "hit")

    assert _lines(kept) == [2], _lines(kept)


def test_filter_by_path_passes_conversation_events_through(tmp):
    """User/assistant/thinking events are context, not candidates."""
    events = [_call("Read", line=1, file_path="/repo/a.py"),
              _user("why", line=2),
              _text("because", line=3),
              {"type": "thinking", "ts": TS.format(4), "line": 4,
               "detail": "hmm"}]

    kept = _PS.filter_by_path(events, "no-such-path")

    assert _lines(kept) == [2, 3, 4], _lines(kept)


# --- filter_line_range ------------------------------------------------------

def test_filter_line_range_is_inclusive_and_rejects_a_malformed_range(tmp):
    """Fail loudly: a silently-empty result would read as "no such events"."""
    events = [_at(TS.format(1), line=n) for n in (1, 2, 3, 4, 5)]
    assert _lines(_PS.filter_line_range(events, "2-4")) == [2, 3, 4]
    assert _lines(_PS.filter_line_range(events, "2-2")) == [2]
    try:
        _PS.filter_line_range(events, "notarange")
    except ValueError:
        return
    raise AssertionError("a malformed --range was accepted")


# --- filter_time ------------------------------------------------------------

def test_filter_time_applies_each_bound_form(tmp):
    """The intra-day boundary is inclusive (>=); a date or datetime crosses days."""
    def at(*stamps):
        return [_at(s if "T" in s else "2026-07-30T" + s, n)
                for n, s in enumerate(stamps, 1)]

    edge = at("11:59:59Z", "12:00:00Z", "12:00:01Z")
    hours = at("09:30:00Z", "12:00:00Z")
    for events, after, before, want in (
            (edge, "12:00:00", None, [2, 3]),
            (edge, None, "12:00:00", [1, 2]),
            (hours, "10", None, [2]),
            (hours, "09:30", None, [1, 2]),
            (at("23:59:59Z", "2026-07-31T00:00:00Z"), "2026-07-31", None, [2]),
            (at("09:00:00Z", "12:00:00Z", "2026-07-31T15:00:00Z"),
             "2026-07-30T12:00:00", "2026-07-31T00:00:00", [2]),
            # A naive timestamp against an aware bound would raise: it reads as UTC.
            (at("09:00:00", "15:00:00"), "2026-07-30T12:00:00", None, [2])):
        kept = _lines(_PS.filter_time(events, after, before))
        assert kept == want, (after, before, kept)


def test_filter_time_drops_an_unparseable_timestamp_only_when_filtering(tmp):
    """No filter parses nothing; a filter drops an event whose ts cannot be read."""
    events = [_at("2026-07-30T12:00:00Z", 1), _at("not-a-timestamp", 2)]
    assert _lines(_PS.filter_time(events, None, None)) == [1, 2]
    assert _lines(_PS.filter_time(events, "00:00:00", None)) == [1]


def test_filter_time_relative_lookback_drops_older_events(tmp):
    now = datetime.now(timezone.utc)
    events = [_at((now - timedelta(days=10)).isoformat(), 1),
              _at(now.isoformat(), 2)]

    # `2d`/`3h`/`1w` all measure back from now; only the recent event survives.
    for arg in ("2d", "3h", "1w"):
        assert _lines(_PS.filter_time(events, arg, None)) == [2], arg


def test_filter_time_rejects_an_unparseable_argument(tmp):
    """`30m` (units are d/h/w) and `2026-99-99` raise, never a silent no-op."""
    for bad in ("30m", "2026-99-99"):
        try:
            _PS.filter_time([_at(TS.format(1))], bad, None)
        except ValueError:
            continue
        raise AssertionError(f"an unparseable --after was accepted: {bad}")


# --- rulecheck primitives ---------------------------------------------------

def test_hr0_extract_backticked_reads_one_well_formed_literal(tmp):
    """A stray backtick means no well-formed literal; guessing would invent one."""
    marker = "Rulecheck Bash: ..."
    for lines, k, want in (
            (["  `ls -la`  ", marker], 1, "ls -la"),
            # A heredoc commit body is one backticked block across several lines.
            (["`git commit -m '", "body line", "'`", marker], 3,
             "git commit -m '\nbody line\n'"),
            (["plain text"], 1, None),
            (["`ls`"], 0, None),  # the marker is the first line
            (["a`b`", marker], 1, None),  # closing head carries its own backtick
            (["`x` `y`", "tail`", marker], 2, None),  # opener with two backticks
            (["echo `x", "tail`", marker], 2, None),  # mid-line: prose
            (["plain prose", "tail`", marker], 2, None)):  # nothing opens
        assert _PS._hr0_extract_backticked(lines, k) == want, lines


def test_hr0_strip_quotes_blanks_quoted_spans(tmp):
    stripped = _PS._hr0_strip_quotes("""grep 'a | b' f "c > d" e""")

    assert "|" not in stripped, stripped
    assert ">" not in stripped, stripped
    assert stripped.startswith("grep "), stripped


def test_hr0_count_pipes_ignores_or_and_quoted_pipes(tmp):
    assert _PS._hr0_count_pipes("a | b | c") == 2
    # `||` is boolean OR, not two pipes.
    assert _PS._hr0_count_pipes("a || b") == 0
    assert _PS._hr0_count_pipes("echo 'a | b'") == 0


def test_hr0_redirect_form_classifies_each_shape(tmp):
    """`<`, `<<` and `<<<` feed input; PowerShell's Out-File is a redirect."""
    for cmd, want in (
            ("ls", "none"), ("ls &> out.txt", "&> file"),
            ("ls > out.txt 2>&1", "> file 2>&1"), ("ls 2>&1 > out.txt", "> file 2>&1"),
            ("ls > out.txt", "other"), ("cat < in.txt", "none"),
            ("cat <<< word", "none"), ("cat <<EOF", "none"),
            ("Get-Item x | Out-File log.txt", "other"),
            ("Get-Item x | tee-object log.txt", "other")):
        assert _PS._hr0_redirect_form(cmd) == want, cmd


# --- _hr0_check_pair --------------------------------------------------------

_TRUE_CLAIM = "`ls -la`\nRulecheck Bash: |=0, timeout=120000, redirect=none, read-first=N/A"


def _claim(literal, timeout="120000", tool="Bash"):
    return (f"{literal}\nRulecheck {tool}: |=0, timeout={timeout}, "
            "redirect=none, read-first=N/A")


def test_hr0_check_pair_checks_the_literal_tool_and_timeout(tmp):
    """A marker vouches only for the command fenced or written above it.

    No explicit timeout means the 120000ms harness default; `bg` only for a
    backgrounded call; a many-line call is claimed by its first line.
    """
    for cmd, bg, timeout, claim, want in (
            ("ls -la", False, None, _TRUE_CLAIM, None),
            ("ls -la", False, None, "just prose", "no-pair"),
            ("rm -rf /", False, None, _TRUE_CLAIM, "no-pair"),
            ("ls -la", False, None, _claim("ls -la"), None),
            # Nothing above the marker: not the message's last line either.
            ("ls -la", False, None,
             "Rulecheck Bash: |=0, timeout=120000, redirect=none, "
             "read-first=N/A\n`ls -la`", "no-pair"),
            ("sleep 1", False, None, _claim("`sleep 1`", "bg"),
             "timeout-mismatch (claimed=bg actual=120000)"),
            ("ls", False, None, _claim("`ls`", tool="PowerShell"),
             "tool-mismatch (claimed=PowerShell actual=Bash)"),
            ("ls -la", False, 5000, _TRUE_CLAIM,
             "timeout-mismatch (claimed=120000 actual=5000)"),
            ("sleep 1", True, None, _claim("`sleep 1`", "bg"), None),
            ("sleep 1", True, None, _claim("`sleep 1`"),
             "timeout-mismatch (claimed=120000 actual=bg)"),
            ("for f in *; do\n  echo $f\ndone", False, None,
             _claim("`for f in *; do`"), None)):
        miss = _PS._hr0_check_pair(cmd, bg, timeout, claim)
        assert miss == want, (cmd, claim, miss)


# --- compute_rulecheck ------------------------------------------------------

def test_rulecheck_is_silent_for_a_truthful_claim(tmp):
    events = [_text(_TRUE_CLAIM, line=1), _call("Bash", line=2, command="ls -la")]

    assert _PS.compute_rulecheck(events) == ""


def test_rulecheck_flags_a_pipe_timeout_or_redirect_mismatch(tmp):
    for cmd, timeout, needles in (
            ("grep x f | wc -l", "120000",
             ("pipe-mismatch (claimed=|=0 actual=|=1)", "L2\ttool_use=tu2\t")),
            ("ls", "5000", ("timeout-mismatch (claimed=5000 actual=120000)",)),
            ("ls > out.txt 2>&1", "120000",
             ("redirect-mismatch", "actual='> file 2>&1'"))):
        report = _PS.compute_rulecheck([_text(_claim(f"`{cmd}`", timeout), line=1),
                                        _call("Bash", line=2, command=cmd)])
        assert all(n in report for n in needles), report


def test_rulecheck_flags_a_call_with_no_pair_at_all(tmp):
    report = _PS.compute_rulecheck([_call("Bash", line=2, command="ls")])

    assert report == "L2\ttool_use=tu2\tmiss=no-pair\tcmd=ls", report


def test_rulecheck_reports_exactly_one_finding_per_offending_call(tmp):
    """Two bad calls, two lines -- and each names its own tool_use id."""
    events = [_call("Bash", line=1, command="a"), _call("Bash", line=2, command="b")]

    report = _PS.compute_rulecheck(events)

    assert len(report.splitlines()) == 2, report
    assert "tool_use=tu1" in report and "tool_use=tu2" in report, report


def test_rulecheck_stops_collecting_text_at_the_turn_boundary(tmp):
    """A claim made in a previous turn does not vouch for this turn's call."""
    events = [_text(_TRUE_CLAIM, line=1),
              _user("do it again", line=2),
              _call("Bash", line=3, command="ls -la")]

    report = _PS.compute_rulecheck(events)

    assert "miss=no-pair" in report, report


def test_rulecheck_joins_assistant_text_across_intra_turn_records(tmp):
    """One response split across records can hold a later call's pair earlier."""
    events = [_text("`ls -la`", line=1),
              _res(line=2),
              _text("Rulecheck Bash: |=0, timeout=120000, redirect=none, "
                    "read-first=N/A", line=3),
              _call("Bash", line=4, command="ls -la")]

    assert _PS.compute_rulecheck(events) == ""


def test_rulecheck_ignores_non_shell_tools(tmp):
    """Only Bash and PowerShell carry the HR0 obligation."""
    events = [_call("Read", line=1, file_path="/repo/a.py")]

    assert _PS.compute_rulecheck(events) == ""


def test_rulecheck_truncates_a_long_command_in_the_finding(tmp):
    long_cmd = "echo " + "x" * 200
    events = [_call("Bash", line=1, command=long_cmd)]

    report = _PS.compute_rulecheck(events)

    cmd_field = report.split("\tcmd=", 1)[1]
    # 80 chars keeps one finding on one line for a hook that reads them.
    assert len(cmd_field) == 80, len(cmd_field)


# --- branch primitives ------------------------------------------------------

def test_branch_msg_id_tolerates_a_missing_or_non_dict_message(tmp):
    assert _PS._branch_msg_id({"message": {"id": "m1"}}) == "m1"
    assert _PS._branch_msg_id({}) is None
    # Real records carry `"message": null` on meta rows.
    assert _PS._branch_msg_id({"message": None}) is None


def test_branch_is_tool_result_detects_a_tool_result_block(tmp):
    tool_res = {"message": {"content": [{"type": "tool_result"}]}}

    assert _PS._branch_is_tool_result(tool_res) is True
    assert _PS._branch_is_tool_result({"message": {"content": "plain"}}) is False
    assert _PS._branch_is_tool_result({"message": None}) is False


def test_branch_summary_renders_each_block_kind(tmp):
    rec = {"message": {"content": [
        {"type": "text", "text": "hello   there"},
        {"type": "thinking", "thinking": "..."},
        {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
        {"type": "tool_result", "content": "done"},
        "not a dict",
    ]}}

    summary = _PS._branch_summary(rec, 500)

    assert "hello there" in summary, summary  # whitespace collapsed
    assert "thinking…" in summary, summary
    assert 'TOOL Bash: {"command": "ls"}' in summary, summary
    assert "result: done" in summary, summary


def test_branch_summary_truncates_to_the_limit(tmp):
    rec = {"message": {"content": "w " * 100}}

    summary = _PS._branch_summary(rec, 20)

    assert summary.endswith("…"), summary
    assert len(summary) == 21, len(summary)


def test_branch_read_records_skips_junk_and_dedupes_by_uuid(tmp):
    path = _write_jsonl(tmp, "mixed.jsonl", [
        "not json at all", "", "[1, 2]", _user_rec("z0", None, "keep", 1)])

    per_file = _PS._branch_read_records([path, path, os.path.join(tmp, "gone.jsonl")])

    # Same file twice: the second pass dedupes to nothing; a missing file drops.
    assert [len(recs) for _p, recs in per_file] == [1, 0], per_file
    kept = per_file[0][1][0]
    assert kept["uuid"] == "z0", kept
    # _line is the 1-based physical line, counted past the junk lines.
    assert kept["_line"] == 4, kept


def test_branch_stats_counts_messages_tools_tokens_and_subagents(tmp):
    recs = [
        _user_rec("u0", None, "go", 1),
        _asst_rec("a1", "u0", "m1", [
            {"type": "tool_use", "name": "Bash", "input": {}},
            {"type": "tool_use", "name": "Task", "input": {}},
        ], 2, usage={"output_tokens": 40}),
        {"type": "system", "uuid": "s1", "message": {"usage": {"output_tokens": 999}}},
    ]

    msgs, tools, out_tok, subagents = _PS._branch_stats(recs)

    # Only user/assistant rows count: the system record's 999 tokens do not.
    assert (msgs, tools, out_tok, subagents) == (2, 2, 40, 1)


# --- compute_branches -------------------------------------------------------

def _forked_session(tmp, name="fork.jsonl"):
    """One prompt answered twice: the first answer is abandoned by a rewind."""
    return _write_jsonl(tmp, name, [
        _user_rec("u0", None, "do the thing", 1),
        _asst_rec("a1", "u0", "msg_1", [
            {"type": "text", "text": "first attempt"},
            {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}},
        ], 2, usage={"output_tokens": 40}),
        _asst_rec("a2", "u0", "msg_2", [{"type": "text", "text": "second attempt"}],
                  3, usage={"output_tokens": 7}),
    ])


def test_branches_finds_a_genuine_fork_and_splits_live_from_abandoned(tmp):
    report = _PS.compute_branches([_forked_session(tmp)])

    assert "1 genuine rewind ·" in report, report
    # The later child is the file's HEAD, so it is the live branch.
    assert "○ ABANDONED L2" in report, report
    assert "● LIVE      L3" in report, report
    assert "abandoned: 1 msgs / 1 tools / 40 output tok" in report, report
    assert "live: 2 msgs / 0 tools / 7 output tok" in report, report
    # The abandoned branch is dumped in full, not summarized.
    assert "full trace:" in report, report
    assert "first attempt" in report, report


def test_branches_walks_the_whole_abandoned_subtree(tmp):
    """An abandoned branch is counted to its full depth, not just the first child."""
    path = _write_jsonl(tmp, "deep.jsonl", [
        _user_rec("u0", None, "do the thing", 1),
        _asst_rec("a1", "u0", "msg_1",
                  [{"type": "tool_use", "id": "t1", "name": "Bash",
                    "input": {"command": "ls"}}], 2, usage={"output_tokens": 10}),
        _result_rec("r1", "a1", "t1", 3),
        _asst_rec("a2", "r1", "msg_2", [{"type": "text", "text": "gave up"}], 4,
                  usage={"output_tokens": 5}),
        {"type": "system", "uuid": "sys1", "parentUuid": "a2",
         "timestamp": TS.format(5), "content": "meta"},
        _asst_rec("b1", "u0", "msg_3", [{"type": "text", "text": "retry"}], 6,
                  usage={"output_tokens": 3}),
    ])

    report = _PS.compute_branches([path])

    assert "1 genuine rewind ·" in report, report
    # a1, r1, a2; the system record is in the subtree but is not a message.
    assert "abandoned: 3 msgs / 1 tools / 15 output tok" in report, report
    assert "gave up" in report, report
    assert "meta" not in report, report


def test_branches_terminates_on_a_self_parented_record(tmp):
    """A record pointing at itself must not spin the live-branch walk forever."""
    path = _write_jsonl(tmp, "cycle.jsonl", [
        _user_rec("u0", None, "go", 1),
        _asst_rec("a1", "a1", "m1", [{"type": "text", "text": "loop"}], 2)])

    report = _PS.compute_branches([path])

    assert "0 genuine rewinds" in report and "No genuine rewinds" in report, report


def test_branches_skips_a_file_with_no_usable_records(tmp):
    empty = _write_jsonl(tmp, "empty.jsonl", [])
    real = _forked_session(tmp)

    report = _PS.compute_branches([empty, real])

    # No section for the empty file, so the survivor is not tagged as one of several.
    assert "empty.jsonl" not in report, report
    assert "1 genuine rewind ·" in report, report


def test_branches_ignores_a_tool_thread_join(tmp):
    """A tool_result and a same-message-id continuation under one tool_use: no rewind."""
    path = _write_jsonl(tmp, "join.jsonl", [
        _user_rec("u0", None, "go", 1),
        _asst_rec("a1", "u0", "m1",
                  [{"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}], 2),
        _result_rec("r1", "a1", "t1", 3),
        _asst_rec("a2", "a1", "m1", [{"type": "text", "text": "done"}], 4),
    ])

    report = _PS.compute_branches([path])

    assert "0 genuine rewinds · 1 tool-thread join ignored" in report, report


def test_branches_handles_no_source_files(tmp):
    report = _PS.compute_branches([])

    assert report.endswith("(no source files)"), report


def test_branches_tags_each_file_when_several_sessions_are_joined(tmp):
    """Folder mode keeps each session's tree separate and says which file it is."""
    one = _forked_session(tmp, "s1.jsonl")
    two = _write_jsonl(tmp, "s2.jsonl", [
        _user_rec("y0", None, "b", 1),
        _asst_rec("y1", "y0", "n1", [{"type": "text", "text": "three"}], 2)])

    report = _PS.compute_branches([one, two])

    assert "[s1.jsonl] 1 genuine rewind" in report, report
    assert "[s2.jsonl] 0 genuine rewinds" in report, report


def test_branches_honours_a_time_window_on_the_branch_point(tmp):
    path = _forked_session(tmp)

    inside = _PS.compute_branches([path], after="2026-07-30")
    outside = _PS.compute_branches([path], after="2026-07-31")

    assert "1 genuine rewind ·" in inside, inside
    # The fork's branch point is on the 30th, so a floor of the 31st hides it.
    assert "0 genuine rewinds" in outside, outside


def test_branches_verbose_stops_truncating_the_summaries(tmp):
    path = _write_jsonl(tmp, "long.jsonl", [
        _user_rec("q0", None, "go", 1),
        _asst_rec("q1", "q0", "m1", [{"type": "text", "text": "word " * 60}], 2),
        _asst_rec("q2", "q0", "m2", [{"type": "text", "text": "live"}], 3)])

    terse = _PS.compute_branches([path])
    verbose = _PS.compute_branches([path], verbose=True)

    assert "…" in terse, terse
    assert "…" not in verbose, verbose
    assert len(verbose) > len(terse)


def test_branches_with_source_tags_a_single_file_on_request(tmp):
    path = _forked_session(tmp)

    assert "[fork.jsonl]" not in _PS.compute_branches([path])
    assert "[fork.jsonl]" in _PS.compute_branches([path], with_source=True)


# --- argv splitting and segment labelling -----------------------------------

def test_split_argv_on_and_keeps_empty_segments(tmp):
    """`--and --and` must survive the split so main() can reject it."""
    assert _PS._split_argv_on_and(["f.jsonl", "--stats"]) == [["f.jsonl", "--stats"]]
    assert _PS._split_argv_on_and([]) == [[]]
    chunks = _PS._split_argv_on_and(["a", "--and", "b", "--and", "--and", "c"])
    assert chunks == [["a"], ["b"], [], ["c"]], chunks


def test_active_mode_flags_lists_every_active_mode(tmp):
    """--hook-event is the hooks mode, alone or with --hooks."""
    for flags, want in (({}, []), ({"stats": True, "latency": True}, ["stats", "latency"]),
                        ({"hook_event": "Stop"}, ["hooks"]),
                        ({"hooks": True, "hook_event": "Stop"}, ["hooks"])):
        assert _PS._active_mode_flags(_ns(**flags)) == want, flags


def test_segment_label_reads_as_typed(tmp):
    """Short-circuit flags win; a mode reads in its CLI spelling, not bg_tasks."""
    for flags, want in (({"version": True, "stats": True}, "--version"),
                        ({"cheat_sheet": True, "version": True}, "--cheat-sheet"),
                        ({"bg_tasks": True}, "--bg-tasks"),
                        ({"hook_event": "Stop"}, "--hooks"),
                        ({"tools": True, "user": True}, "--tools+--user"),
                        ({}, "(default)")):
        assert _PS._segment_label(_ns(**flags)) == want, flags


# --- _run_segment -----------------------------------------------------------

def _segment_events():
    return [_call("Bash", line=1, second=1, command="echo alpha"),
            _call("Read", line=2, second=2, file_path="/repo/beta.py"),
            _user("hello", line=3, second=3)]


def test_run_segment_dispatches_the_selected_mode(tmp):
    output = _PS._run_segment(_ns(commands=True), _segment_events(), [])

    assert output.startswith("SHELL COMMANDS"), output
    assert "$ echo alpha" in output, output


def test_run_segment_short_circuits_version_and_the_cheat_sheet(tmp):
    """Per-segment, so `--cheat-sheet` inside an --and chain prints the table."""
    output = _PS._run_segment(_ns(version=True), [], [])
    assert output == f"parse_session.py {_PS.__version__}", output
    output = _PS._run_segment(_ns(cheat_sheet=True), _segment_events(), [])
    assert output == _PS._LINE_GREP_CHEAT_SHEET
    assert "--line-grep" in output, output[:200]


def test_run_segment_type_filters_admit_their_own_event_kind(tmp):
    events = [_call("Bash", line=1, second=1, command="echo alpha"),
              _res(line=2, second=2, detail="plain output"),
              _user("hello", line=3, second=3),
              _text("hi back", line=4, second=4),
              {"type": "thinking", "ts": TS.format(5), "line": 5, "detail": "hmm"}]

    def kept(**flags):
        return [ln.split()[0] for ln in
                _PS._run_segment(_ns(**flags), events, []).splitlines() if ln]

    assert kept(tools=True) == ["L1"]
    assert kept(results=True) == ["L2"]
    assert kept(user=True) == ["L3"]
    assert kept(assistant=True) == ["L4"]
    assert kept(thinking=True) == ["L5"]
    assert kept(conversation=True) == ["L3", "L4"]
    # Unioned, not intersected: two filters widen the selection.
    assert kept(tools=True, user=True) == ["L1", "L3"]


def test_run_segment_errors_filter_keeps_only_failing_results(tmp):
    """--errors alone narrows results to the ones that actually failed."""
    events = [_res(line=1, second=1, detail="all good"),
              _res(line=2, second=2, detail="Traceback (most recent call last)"),
              _call("Bash", line=3, second=3, command="ls")]

    output = _PS._run_segment(_ns(errors=True), events, [])

    assert output.startswith("L2"), output
    assert len(output.splitlines()) == 1, output


def test_run_segment_agents_and_full_force_verbose(tmp):
    """Agent spawns are shown for their prompts, which truncation would hide."""
    for args in (_ns(agents=True), _ns(full=True, timeline=True)):
        _PS._run_segment(args, _segment_events(), [])
        assert args.verbose is True


def test_run_segment_applies_the_path_tool_and_range_filters(tmp):
    # `beta` matches the Read, not the Bash command.
    for flags, present, absent in (
            ({"commands": True, "path": "alpha"}, "$ echo alpha", None),
            ({"commands": True, "path": "beta"}, None, "$ echo alpha"),
            ({"tools": True, "tool": "Read"}, "Read(", "Bash(")):
        output = _PS._run_segment(_ns(**flags), _segment_events(), [])
        assert present is None or present in output, (flags, output)
        assert absent is None or absent not in output, (flags, output)
    output = _PS._run_segment(_ns(tools=True, range="2-3"), _segment_events(), [])
    assert output.startswith("L2") and "L1" not in output, output


def test_run_segment_grep_keeps_whole_matching_blocks(tmp):
    """--grep is block-level: any matching line keeps its whole block.

    A report's banner is its own block, filtered like any other.
    """
    def grep(pattern, detail=None, **flags):
        events = _segment_events()
        if detail is not None:
            events[0]["paired_result"] = {
                "type": "tool_result", "ts": TS.format(2), "line": 9,
                "detail": detail, "is_error": False}
        return _PS._run_segment(_ns(grep=pattern, **flags), events, [])

    output = grep("alpha", tools=True)
    assert "echo alpha" in output and "beta.py" not in output, output
    output = grep("alpha", "alpha\nsecond line", pairs=True)
    assert "└─ RESULT" in output and "second line" in output, output
    assert "beta.py" not in output, output
    output = grep("alpha", commands=True)
    assert "SHELL COMMANDS" not in output and "$ echo alpha" in output, output
    output = grep("needle", "needle in the output", pairs=True)
    assert output.startswith("L1") and "beta.py" not in output, output


def test_run_segment_does_not_consume_the_shared_event_list(tmp):
    """Every --and segment runs against the same loaded lists."""
    events = _segment_events()
    before = list(events)

    _PS._run_segment(_ns(commands=True, range="1-1"), events, [])
    second = _PS._run_segment(_ns(tools=True), events, [])

    assert events == before
    assert "beta.py" in second, second


# --- main() -----------------------------------------------------------------

def test_main_version_and_cheat_sheet_need_no_jsonl(tmp):
    code, out, _err = _run_main(tmp, ["--version"])
    assert code == 0, code
    assert out.strip() == f"parse_session.py {_PS.__version__}", out
    code, out, _err = _run_main(tmp, ["--cheat-sheet"])
    assert code == 0, code
    assert "--line-grep" in out, out[:200]


def test_main_forces_utf8_on_a_non_utf8_stdout(tmp):
    """Session content carries characters a cp1250/cp932 console cannot encode."""
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="")
    saved_argv = sys.argv
    try:
        sys.argv = ["parse_session.py", "--version"]
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
            try:
                _PS.main()
            except SystemExit:
                pass
        stream.flush()
    finally:
        sys.argv = saved_argv

    assert stream.encoding == "utf-8", stream.encoding
    assert raw.getvalue().decode("utf-8").strip() == (
        f"parse_session.py {_PS.__version__}")


def test_main_missing_file_exits_one_with_a_message_on_stderr(tmp):
    missing = os.path.join(tmp, "nope.jsonl")

    code, out, err = _run_main(tmp, [missing, "--stats"])

    assert code == 1, code
    assert out == "", out
    assert f"File not found: {missing}" in err, err


def test_main_api_errors_lists_both_record_shapes_and_keeps_the_assistant_lines(tmp):
    """An assistant error record gains an --api-errors row and stays an assistant line."""
    def stub(uuid, second, text, **fields):
        return _asst_rec(uuid, None, uuid, [{"type": "text", "text": text}], second,
                         usage={"input_tokens": 0, "output_tokens": 0}, isApiErrorMessage=True, **fields)
    nested = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    path = _write_jsonl(tmp, "apierr.jsonl", [
        _user_rec("u1", None, "run the tests", 0),
        {"type": "system", "subtype": "api_error", "uuid": "e1", "timestamp": TS.format(5), "level": "error",
         "error": {"status": 529, "error": nested}, "retryInMs": 1000, "retryAttempt": 1, "maxRetries": 10},
        stub("a1", 10, "API Error: 529 Overloaded", apiErrorStatus=529, error="server_error"),
        _user_rec("u2", None, "try again", 20),
        stub("a2", 21, "You've hit your session limit · resets 3pm", error="rate_limit")])

    code, out, err = _run_main(tmp, [path, "--api-errors", "--and", "--stats"])

    assert (code, err) == (None, ""), (code, err)
    assert out.split("\n===== --stats =====\n")[0].splitlines()[1:] == [  # the system row unwraps error.error.error
        "===== --api-errors =====", "API ERRORS", "=" * 40,
        "L2    [2026-07-30 12:00:05] system     kind=overloaded  status=529  type=overloaded_error  attempt=1/10"
        "  retryIn=1000ms", "  msg: Overloaded",
        "L3    [2026-07-30 12:00:10] assistant  kind=overloaded", "  msg: API Error: 529 Overloaded",
        "L5    [2026-07-30 12:00:21] assistant  kind=rate_limit", "  msg: You've hit your session limit · resets 3pm",
        "Total: 3 API errors, rate-limit hits (account cap): 1"], out
    assert "SESSION STATISTICS" in out and "Asst msgs:  2" in out, out
    default = _run_main(tmp, [path])[1]
    assert re.findall(r"^L(\d) .*ASSISTANT", default, re.M) == ["3", "5"], default


def test_main_branches_mode_reads_the_raw_records(tmp):
    """--branches re-reads the source file rather than the event stream."""
    path = _forked_session(tmp)

    _code, out, _err = _run_main(tmp, [path, "--branches"])

    assert "1 genuine rewind ·" in out, out
    assert "○ ABANDONED" in out, out


def _projects_dir(tmp, slug):
    """A fake ~/.claude/projects/<slug>/ under the HOME _run_main sets."""
    path = os.path.join(tmp, ".claude", "projects", slug)
    os.makedirs(path, exist_ok=True)
    return path


def test_main_resolves_a_bare_session_id(tmp):
    """A session ID is not a path: main() probes ~/.claude/projects for it."""
    project = _projects_dir(tmp, "-repo-one")
    _simple_session(project, "abc123.jsonl")

    code, out, err = _run_main(tmp, ["abc123", "--commands"])

    assert code is None, code
    assert err == "", err
    assert "$ echo alpha" in out, out


def test_main_rejects_an_ambiguous_session_id(tmp):
    """The same ID under two projects is never resolved silently."""
    for slug in ("-repo-one", "-repo-two"):
        _simple_session(_projects_dir(tmp, slug), "dup.jsonl")

    code, out, err = _run_main(tmp, ["dup", "--commands"])

    assert code == 1, code
    assert out == "", out
    assert "Ambiguous session ID 'dup' — matches 2 files:" in err, err
    assert err.count("dup.jsonl") == 2, err


def test_main_find_linegrep_replaces_the_mode_run(tmp):
    path = _simple_session(tmp)

    code, out, err = _run_main(tmp, [path, "--commands", "--find-linegrep"])

    assert code is None, code
    assert err == "", err
    assert out.startswith("FIND --line-grep"), out
    assert "mode: --commands" in out, out
    # The mode's own report is replaced by the search, not printed alongside.
    assert "SHELL COMMANDS" not in out, out


def test_main_walks_a_directory_and_follows_a_symlinked_subdirectory(tmp):
    folder = os.path.join(tmp, "corpus")
    staged = os.path.join(tmp, "staged")
    os.makedirs(folder)
    os.makedirs(staged)
    _simple_session(staged, "linked.jsonl")
    try:
        os.symlink(staged, os.path.join(folder, "link"), target_is_directory=True)
    except OSError:
        _util.skip("this platform cannot create directory symlinks")

    _code, out, err = _run_main(tmp, [folder, "--commands"])

    assert "$ echo alpha" in out, out
    assert err == "", err


def test_main_directory_context_growth_is_per_file_and_the_request_span_is_not(tmp):
    """agent-y's every record is agent-x's too, yet it keeps its turn."""
    folder, sub = os.path.join(tmp, "dirmode"), os.path.join(tmp, "dirmode", "s1", "subagents")
    os.makedirs(sub)
    use = [{"input_tokens": 10, "cache_read_input_tokens": n, "output_tokens": 5} for n in (1000, 2000, 50000)]
    agent = [_user_rec("su1", None, "look", 5), _asst_rec("sa1", "su1", "m9", [], 6, usage=use[2])]
    paths = [_write_jsonl(folder, "s1.jsonl", [
        _user_rec("u1", None, "research this", 0), _asst_rec("a1", "u1", "m1", [], 2, usage=use[0]),
        _result_rec("u2", "a1", "t1", 3), _asst_rec("a2", "u2", "m2", [], 4, usage=use[1])]),
        _write_jsonl(sub, "agent-x.jsonl", agent), _write_jsonl(sub, "agent-y.jsonl", agent[1:])]

    out = _run_main(tmp, [folder, "--context-growth"])[1]

    singles = [_run_main(tmp, [p, "--context-growth"])[1] for p in paths]
    assert [re.findall(r"L(\d+) +([\d,]+)", s) for s in singles] == [
        [("4", "2,010")], [("2", "50,010")], [("1", "50,010")]], singles
    assert out == "\n".join(f"----- {p} -----\n{s}" for p, s in zip(paths, singles)), out
    spans = [re.findall(r"Req span: +(\d+m \d+s)", _run_main(tmp, [p, "--stats"])[1]) for p in (folder, paths[0])]
    assert spans == [["0m 4s"], ["0m 2s"]], spans  # every file's requests, else the one file's


def test_main_rejects_a_directory_with_no_jsonl(tmp):
    folder = os.path.join(tmp, "empty")
    os.makedirs(folder, exist_ok=True)

    code, _out, err = _run_main(tmp, [folder, "--commands"])

    assert code == 1, code
    assert "No *.jsonl files under" in err, err


def test_main_rejects_a_malformed_chain(tmp):
    """--line-grep filters the one load of the chain, so a later segment cannot."""
    path = _simple_session(tmp)
    for argv, needles in (
            ([path, "--stats", "--commands", "--and", "--latency"],
             ("exactly", "ONE mode flag")),
            ([path, "--commands", "--and"], ("is empty",)),
            ([path, "--commands", "--and", path, "--stats"], ("may appear only in",)),
            ([path, "--commands", "--and", "--stats", "--line-grep", "tool_use"],
             ("pre-parse filter",)),
            (["--stats"], ("required: jsonl",))):
        code, _out, err = _run_main(tmp, argv)
        assert code == 2, (argv, code)
        assert all(n in err for n in needles), err


def test_main_writes_to_the_output_file(tmp):
    path = _simple_session(tmp)
    dest = os.path.join(tmp, "report.txt")

    _code, out, _err = _run_main(tmp, [path, "--commands", "-o", dest])

    assert f"Output written to {dest}" in out, out
    with open(dest, encoding="utf-8") as fh:
        body = fh.read()
    assert "$ echo alpha" in body, body


def test_main_reports_a_failing_segment_and_exits_one(tmp):
    """A segment that raises does not abort the chain, but the run exits 1."""
    path = _simple_session(tmp)

    code, out, err = _run_main(
        tmp, [path, "--commands", "--after", "30m", "--and", "--stats"])

    assert code == 1, code
    assert "segment 0 (--commands) failed" in err, err
    # The healthy segment still produced its report.
    assert "SESSION STATISTICS" in out, out


def test_main_timing_writes_phase_timings_to_stderr(tmp):
    path = _simple_session(tmp)

    _code, out, err = _run_main(tmp, [path, "--commands", "--timing"])

    assert "$ echo alpha" in out, out
    assert "TOTAL (instrumented phases)" in err, err
    assert "extract_events" in err, err


# --- find_linegrep helpers --------------------------------------------------

def test_gather_jsonl_returns_the_file_or_the_folder_contents(tmp):
    folder = os.path.join(tmp, "corpus")
    os.makedirs(folder, exist_ok=True)
    one = _simple_session(folder, "one.jsonl")
    two = _simple_session(folder, "two.jsonl")
    _write_jsonl(folder, "notes.txt", [{"ignored": True}])

    assert _PS._gather_jsonl(one) == [one]
    # Sorted, and the non-jsonl file is not part of the corpus.
    assert _PS._gather_jsonl(folder) == sorted([one, two])


def test_cache_parse_keeps_the_line_number_and_skips_blanks(tmp):
    path = _write_jsonl(tmp, "gappy.jsonl", [
        _user_rec("u0", None, "hi", 1), "", _user_rec("u1", None, "again", 2)])

    cached = _PS._cache_parse(path)

    # The blank line is dropped but does not shift the numbering.
    assert [line_num for line_num, _raw, _objs in cached] == [1, 3]
    assert cached[0][2][0]["uuid"] == "u0"


def test_cache_parse_salvages_a_torn_line_holding_two_records(tmp):
    """Interleaved writes concatenate two records onto one physical line."""
    one = json.dumps(_user_rec("u0", None, "hi", 1), separators=(",", ":"))
    two = json.dumps(_user_rec("u1", None, "again", 2), separators=(",", ":"))
    path = _write_jsonl(tmp, "torn.jsonl", [one + two])

    cached = _PS._cache_parse(path)

    assert len(cached) == 1, cached
    assert [obj["uuid"] for obj in cached[0][2]] == ["u0", "u1"]


def test_build_from_cache_matches_extract_events(tmp):
    """The cache path must give byte-identical results from a reused parse."""
    path = _simple_session(tmp)

    direct_ev, direct_meta = _PS.extract_events(path)
    cached_ev, cached_meta = _PS._build_from_cache(
        _PS._cache_parse(path), path, None, None)

    assert cached_ev == direct_ev
    assert cached_meta == direct_meta
    assert all(e["src"] == path for e in cached_ev)


def test_build_from_cache_applies_a_literal_regex_or_compiled_line_filter(tmp):
    """A regex or compiled filter selects the same lines as the literal one."""
    path = _simple_session(tmp)
    cached = _PS._cache_parse(path)

    literal, _meta = _PS._build_from_cache(cached, path, "tool_use", None)

    # The user prompt's line carries no `tool_use`, so its event is gone.
    types = [e["type"] for e in literal]
    assert "user_message" not in types and "tool_call" in types, types
    regex, _meta = _PS._build_from_cache(cached, path, "tool_use|no_such", None)
    assert [e["type"] for e in regex] == types
    compiled, _meta = _PS._build_from_cache(
        cached, path, re.compile("tool_use", re.IGNORECASE), None)
    assert compiled == literal


def test_load_from_caches_sorts_and_links_like_the_load_path(tmp):
    path = _simple_session(tmp)
    caches = [(path, _PS._cache_parse(path))]

    events, _meta = _PS._load_from_caches(caches, None)

    assert [e["ts"] for e in events] == sorted(e["ts"] for e in events)
    call = next(e for e in events if e["type"] == "tool_call")
    # link_pairs ran: the call found its result.
    assert call.get("paired_result"), call


def test_count_admitted_counts_raw_lines_case_insensitively(tmp):
    path = _simple_session(tmp)
    caches = [(path, _PS._cache_parse(path))]

    assert _PS._count_admitted(caches, "ASSISTANT") == 1
    assert _PS._count_admitted(caches, "no-such-token") == 0
    assert _PS._count_admitted(caches, "timestamp") == 3


def test_scan_linegrep_candidates_counts_admitting_lines(tmp):
    path = _simple_session(tmp)

    total, counts = _PS._scan_linegrep_candidates([path], "Bash")

    assert total == 3, total
    # Every record carries a timestamp; only the assistant record has a usage.
    assert counts['"timestamp":'] == 3, counts['"timestamp":']
    assert counts['"usage":'] == 1, counts['"usage":']
    assert counts['"name":"Bash"'] == 1, counts['"name":"Bash"']


def test_scan_linegrep_candidates_ignores_blank_lines_and_unreadable_paths(tmp):
    """`total` is every percentage's denominator: blank lines are not records."""
    path = _write_jsonl(tmp, "gappy.jsonl", [
        _user_rec("u0", None, "hi", 1), "", _user_rec("u1", None, "again", 2)])

    total, _counts = _PS._scan_linegrep_candidates([path], None)
    assert total == 2, total
    total, counts = _PS._scan_linegrep_candidates(
        [os.path.join(tmp, "does-not-exist.jsonl")], None)
    assert (total, counts) == (0, {}), (total, counts)


def test_shared_value_substrings_finds_a_cross_value_discriminator(tmp):
    shared = _PS._shared_value_substrings({"tool_use", "tool_result"})

    # `tool_` spans both record kinds, which no single `"type":"X"` can.
    assert "tool_" in shared, shared
    # Longest first, so the most selective shared substring is tried first.
    assert shared == sorted(shared, key=lambda s: -len(s))
    assert _PS._shared_value_substrings({"abc", "xyz"}) == []
    values = {"alpha_one", "alpha_two", "beta"}
    assert "alpha_" in _PS._shared_value_substrings(values, min_share=2)
    assert _PS._shared_value_substrings(values, min_share=3) == []


# --- find_linegrep ----------------------------------------------------------

def test_find_linegrep_recommends_a_result_preserving_filter(tmp):
    path = _simple_session(tmp)

    report = _PS.find_linegrep(path, _ns(commands=True, jsonl=path))

    assert "mode: --commands" in report, report
    assert "files: 1" in report and "total lines: 3" in report, report
    # The recommended pattern was verified SAFE; which of equal ties wins is
    # not asserted, as the candidate pool is a set.
    recommend = [ln for ln in report.splitlines() if ln.startswith("RECOMMEND")]
    assert len(recommend) == 1, report
    pattern = recommend[0].split("--line-grep '", 1)[1].rsplit("'", 1)[0]
    assert f"SAFE     {pattern}" in report, report


def test_find_linegrep_refuses_to_recommend_for_a_mode_that_matched_nothing(tmp):
    """With empty output every filter reproduces the baseline: no recommendation."""
    path = _simple_session(tmp)

    report = _PS.find_linegrep(path, _ns(thinking=True, jsonl=path))

    assert "data-independent" in report, report
    assert "RECOMMEND" not in report, report


def test_find_linegrep_falls_back_to_a_two_way_union(tmp):
    """Two disjoint record kinds leave no safe single substring: the OR search answers."""
    path = _write_jsonl(tmp, "split.jsonl", [
        _user_rec("u0", None, "list the files", 1, userType="external"),
        _asst_rec("a1", "u0", "m1", [{"type": "text", "text": "ok"}], 2),
        _result_rec("r1", "a1", "t1", 3),
    ])

    report = _PS.find_linegrep(path, _ns(conversation=True, jsonl=path))

    assert "RECOMMEND (OR" in report, report
    assert "admits 2/3" in report, report
    # `"userType":` is the only key unique to the user prompt's line.
    assert '"userType":' in report.rsplit("RECOMMEND", 1)[1], report


def test_find_linegrep_reports_a_folder_it_cannot_search(tmp):
    folder = os.path.join(tmp, "empty")
    os.makedirs(folder, exist_ok=True)

    report = _PS.find_linegrep(folder, _ns(commands=True, jsonl=folder))

    assert report.endswith(f"(no *.jsonl under {folder})"), report
    _simple_session(tmp)
    report = _PS.find_linegrep(tmp, _ns(context_growth=True, jsonl=tmp))
    assert "does not apply" in report and "RECOMMEND" not in report, report


def test_try_or_union_returns_none_when_no_pair_preserves_the_result(tmp):
    path = _simple_session(tmp)
    caches = [(path, _PS._cache_parse(path))]
    seg = _ns(conversation=True, jsonl=path)
    baseline = _PS._run_segment(seg, *_PS._load_from_caches(caches, None))

    result = _PS._try_or_union(
        caches, seg, baseline, [('"text":', 1), ('"model":', 1)], 3)

    assert result is None, result
