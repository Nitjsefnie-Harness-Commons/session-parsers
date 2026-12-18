"""Suite for parse_session.py's timing passes: tool latency, reply latency,
turn tables and context growth.

A wrong number still renders as a number, so every assertion is on a value the
report states. Each reply-latency rule is pinned differentially: user text, hook output included, starts a wait;
an interrupt ends one, its wait listed not counted; a replayed prompt is invisible. Input is synthetic.
"""
# pylint: disable=protected-access
import datetime as dt
import json
import os
import re
import sys

import pytest

import _util

_PS = _util.load(_util.script("parse_session.py"))

_BASE = dt.datetime(2026, 7, 30, 12, 0, 0, tzinfo=dt.timezone.utc)


def _ts(offset):
    """ISO timestamp `offset` seconds after a fixed base — never the clock."""
    return (_BASE + dt.timedelta(seconds=offset)).isoformat().replace("+00:00", "Z")


# --- shared report readers --------------------------------------------------

def _line(report, prefix):
    """The first report line starting with `prefix`, stripped."""
    for ln in report.splitlines():
        if ln.strip().startswith(prefix):
            return ln.strip()
    raise AssertionError(f"no {prefix!r} line in report:\n{report}")


def _section_rows(report, header_prefix):
    """Non-blank lines following `header_prefix`, up to the next blank line."""
    out = []
    started = False
    for ln in report.splitlines():
        if not started:
            started = ln.strip().startswith(header_prefix)
            continue
        if not ln.strip():
            break
        out.append(ln)
    return out


# --- _bucket_label ----------------------------------------------------------

_SPEC = [("low", 0.0, 1.0), ("high", 1.0, 2.0)]


def test_bucket_label_is_lower_inclusive_upper_exclusive(tmp):
    assert _PS._bucket_label(0.0, _SPEC) == "low"
    assert _PS._bucket_label(0.999, _SPEC) == "low"
    # The edge value belongs to the bucket it opens, not the one it closes.
    assert _PS._bucket_label(1.0, _SPEC) == "high"
    assert _PS._bucket_label(1.999, _SPEC) == "high"


def test_bucket_label_returns_none_outside_every_bucket(tmp):
    assert _PS._bucket_label(2.0, _SPEC) is None
    assert _PS._bucket_label(-0.5, _SPEC) is None


# --- compute_latency --------------------------------------------------------

def _call(name, start, end, line=1, etype="tool_call", **over):
    """A tool call paired with a result `end - start` seconds later."""
    event = {
        "type": etype, "ts": _ts(start), "line": line,
        "tool_use_id": f"tu{line}", "tool_input": {},
        "paired_result": {"ts": _ts(end)},
    }
    if name is not None:
        event["tool_name"] = name
    event.update(over)
    return event


_LAT_BUCKETS = ["[0, 100ms)", "[100ms, 1s)", "[1s, 5s)",
                "[5s, 30s)", "[30s, 2m)", "[2m, inf)"]


def _tool_row(report, tool):
    """(n, avg, max, [6 bucket counts]) from the row starting with `tool`."""
    for ln in report.splitlines():
        parts = ln.split()
        if len(parts) == 10 and parts[0] == tool:
            return int(parts[1]), parts[2], parts[3], [int(p) for p in parts[4:]]
    raise AssertionError(f"no histogram row for {tool!r}:\n{report}")


def test_latency_bucket_edges_land_in_the_opening_bucket(tmp):
    """A duration exactly on an edge counts once, in the upper bucket."""
    events = [_call("Bash", 0, edge, line=i)
              for i, edge in enumerate([0.1, 1.0, 5.0, 30.0, 120.0], start=1)]

    report = _PS.compute_latency(events)

    # Columns are positional, so pin the header labels first.
    header = _line(report, "tool")
    assert [lbl for lbl in _LAT_BUCKETS if lbl in header] == _LAT_BUCKETS, header
    assert [header.index(lbl) for lbl in _LAT_BUCKETS] == \
        sorted(header.index(lbl) for lbl in _LAT_BUCKETS), header

    n, _avg, _mx, buckets = _tool_row(report, "Bash")
    assert n == 5
    assert dict(zip(_LAT_BUCKETS, buckets)) == {
        "[0, 100ms)": 0, "[100ms, 1s)": 1, "[1s, 5s)": 1,
        "[5s, 30s)": 1, "[30s, 2m)": 1, "[2m, inf)": 1}, buckets


def test_latency_reports_per_tool_count_average_and_max(tmp):
    events = [_call("Bash", 0, 1, line=1), _call("Bash", 0, 3, line=2)]

    n, avg, mx, _buckets = _tool_row(_PS.compute_latency(events), "Bash")

    assert (n, avg, mx) == (2, "2.00s", "3.00s")


def test_latency_averages_only_over_the_tools_own_calls(tmp):
    """A second tool's durations must not leak into the first tool's mean."""
    events = [_call("Bash", 0, 1, line=1), _call("Read", 0, 9, line=2)]

    report = _PS.compute_latency(events)

    assert _tool_row(report, "Bash")[1] == "1.00s"
    assert _tool_row(report, "Read")[1] == "9.00s"


def test_latency_orders_tools_by_total_time_spent(tmp):
    """Ranking by total, not by call count."""
    events = [_call("Bash", 0, 1, line=1), _call("Bash", 0, 1, line=2),
              _call("Bash", 0, 1, line=3), _call("Read", 0, 10, line=4)]

    rows = [ln.split()[0] for ln in _PS.compute_latency(events).splitlines()
            if len(ln.split()) == 10 and ln.split()[0] in ("Bash", "Read")]

    assert rows == ["Read", "Bash"], rows


def test_latency_clamps_a_negative_duration_to_zero(tmp):
    """A result timestamped before its call counts, at zero."""
    n, avg, mx, buckets = _tool_row(
        _PS.compute_latency([_call("Bash", 5, 1, line=1)]), "Bash")

    assert (n, avg, mx) == (1, "0.00s", "0.00s")
    assert dict(zip(_LAT_BUCKETS, buckets))["[0, 100ms)"] == 1, buckets
    assert sum(buckets) == 1, buckets


def test_latency_slowest_list_is_capped_at_twenty(tmp):
    events = [_call("Bash", 0, i, line=i) for i in range(1, 26)]

    rows = _section_rows(_PS.compute_latency(events), "SLOWEST 20 CALLS:")[1:]

    assert len(rows) == 20, len(rows)
    assert "25.00s" in rows[0], rows[0]
    assert "6.00s" in rows[-1], rows[-1]
    # The five fastest calls are the ones dropped.
    assert not any("  5.00s" in r for r in rows), rows


def test_latency_names_an_untitled_agent_spawn_agent(tmp):
    """agent_spawn carries no tool_name of its own in older records."""
    events = [_call(None, 0, 4, line=1, etype="agent_spawn")]

    assert _tool_row(_PS.compute_latency(events), "Agent")[0] == 1


def test_latency_skips_calls_with_an_unparseable_timestamp(tmp):
    events = [_call("Bash", 0, 1, line=1, ts="not-a-timestamp")]

    assert "(no paired tool call/result events)" in _PS.compute_latency(events)


def test_latency_skips_calls_with_no_paired_result(tmp):
    events = [_call("Bash", 0, 1, line=1, paired_result=None)]

    assert "(no paired tool call/result events)" in _PS.compute_latency(events)


def test_latency_ignores_non_tool_events(tmp):
    """A user message carrying a paired_result is not a tool call."""
    events = [{"type": "user_message", "ts": _ts(0), "line": 1,
               "detail": "hi", "paired_result": {"ts": _ts(9)}}]

    assert "(no paired tool call/result events)" in _PS.compute_latency(events)


# --- reply-latency classifiers ----------------------------------------------

def test_is_word_drops_short_numeric_and_stopword_tokens(tmp):
    assert _PS._is_word("parser")
    assert _PS._is_word("abc")
    assert _PS._is_word("reply-latency")
    assert _PS._is_word("min_count")
    assert not _PS._is_word("ab")           # under three characters
    assert not _PS._is_word("800px")        # digit — dimension/hex junk
    assert not _PS._is_word("71e3af8")
    assert not _PS._is_word("the")          # stopword
    assert not _PS._is_word("don't")        # contraction stopword, kept whole


def test_is_human_prompt_rejects_synthetic_user_records(tmp):
    for marker in ("<task-notification>", "<observed_from_primary_session>",
                   "<system-reminder>", "<post-tool-use>", "<bash-input>",
                   "<command-name>"):
        assert not _PS._is_human_prompt({"detail": marker + "x"}), marker


def test_is_human_prompt_accepts_typed_text_and_rejects_empty(tmp):
    assert _PS._is_human_prompt({"detail": "  refactor the parser"})
    assert not _PS._is_human_prompt({"detail": ""})
    assert not _PS._is_human_prompt({"detail": None})
    assert not _PS._is_human_prompt({})


# --- reply-latency pairs ----------------------------------------------------

_INT = "[Request interrupted by user]"


def _u(text, at, line, uuid="", src="a.jsonl", **over):
    event = {"type": "user_message", "ts": _ts(at), "line": line, "detail": text,
             "uuid": uuid, "src": src, "prompt": _PS._is_prompt_text(text)}
    event.update(over)
    return event


def _m(kind, at, line, src="a.jsonl", **over):
    """A meta event of `kind` the reply-latency walk reads."""
    return {"type": kind, "ts": _ts(at), "line": line, "src": src, **over}


def _a(text, at, line, model="m1", src="a.jsonl", **over):
    """The assistant line that opens a request: its usage record."""
    return _m("assistant_usage", at, line, src, model=model, detail=text, **over)


@pytest.mark.parametrize("items, expected", [
    # Instrumentation starts and restarts the wait like any other text.
    ([_u("<bash-input>ls", 0, 1), _u("<bash-stdout>a", 1, 2), _a("ok", 4, 3)], [(3.0, 2, "m1")]),
    # Whitespace-only text and a tool result move nothing; a bad timestamp keeps the anchor.
    ([_u("prompt", 0, 1), _u(" \n", 1, 2), _m("tool_result", 2, 3), _u("again", 3, 4, ts="bad"),
      _a("ok", 6, 5)], [(6.0, 1, "m1")]),
    # A top-level image anchors; the prompt marker of a skipped duplicate does not.
    ([_m("prompt", 0, 1, image=True, uuid="i1"), _a("ok", 2, 2), _m("prompt", 5, 3), _a("ok", 9, 4)],
     [(2.0, 1, "m1")]),
    # A record's blocks share its uuid and line, and another file may reuse it: no replay.
    # The interrupt is settled per record: the record's other text still anchors.
    ([_u("p", 0, 1), _u(_INT, 4, 2, uuid="A"), _u("new", 4, 2, uuid="A"), _a("ok", 8, 3),
      _u("three", 0, 3, uuid="A", src="b.jsonl"), _a("ok", 3, 4, src="b.jsonl")],
     [(4.0, 1, "(interrupted)"), (4.0, 2, "m1"), (3.0, 3, "m1")]),
    ([_u("p", 0, 1), _u("new", 4, 2, uuid="B"), _u(_INT, 4, 2, uuid="B"), _a("ok", 8, 3)], [(4.0, 2, "m1")]),
    # Records torn onto one line keep the user's first, whatever the list order.
    ([_a("ok", 3, 1), _u("p", 0, 1)], [(3.0, 1, "m1")]),
    ([_a("ok", 3, 1), _m("prompt", 0, 1, image=True)], [(3.0, 1, "m1")]),
    # The walk keeps to the anchor's file, and its first assistant line ends the wait.
    ([_u("prompt", 0, 1), _a("other", 55, 1, src="b.jsonl"), _a("ok", 30, 2), _a("ok", 40, 3),
      _u("dangling", 50, 4)], [(30.0, 1, "m1")]),
    # A rate-limit line (in either list order), a <synthetic> stub or a line of an open
    # request ends it untimed; another API-error line with a real model is timed.
    ([_u("p", 0, 1), _a("x", 5, 2), _m("api_error_message", 5, 2, error="rate_limit"), _a("ok", 7, 3)], []),
    ([_u("p", 0, 1), _m("api_error_message", 5, 2, error="overloaded"), _a("x", 5, 2)], [(5.0, 1, "m1")]),
    ([_u("p", 0, 1), _a("x", 5, 2, model="<synthetic>"), _a("ok", 7, 3)], []),
    ([_u("p", 0, 1), _m("assistant_line", 5, 2), _a("ok", 7, 3)], []),
    # A system/api_error cancels the attempt; another system record does not.
    ([_u("p", 0, 1), _m("system", 2, 2, subtype="api_error"), _a("ok", 5, 3)], []),
    ([_u("p", 0, 1), _m("system", 2, 2, subtype="turn_duration"), _a("ok", 5, 3)], [(5.0, 1, "m1")]),
    # Unparseable or negative: no measurement, and the wait still ends.
    ([_u("p", 0, 1, ts="bad"), _a("ok", 5, 2)], []),
    ([_u("p", 0, 1), _a("ok", 5, 2, ts=""), _a("ok", 9, 3)], []),
    ([_u("p", 10, 1), _a("ok", 5, 2), _a("ok", 19, 3)], []),
    ([_u("p", 0, 1), _m("tool_result", 1, 2)], []),
    # The interrupt marker's other spelling, indented, ends the wait and starts none.
    ([_u("p", 0, 1), _u("  [Request interrupted by user for tool use]", 7, 2), _a("ok", 20, 3)],
     [(7.0, 1, "(interrupted)")]),
])
def test_reply_latency_pairs_follow_the_wait_rules(tmp, items, expected):
    pairs = _PS._collect_reply_latency_pairs(items, None, None, None)

    assert [(dur, ev["line"], label) for dur, ev, label in pairs] == expected


# --- compute_reply_latency --------------------------------------------------

def _convo(specs, gap=100):
    """Alternating prompt/reply events from (prompt, latency, model), `gap` apart."""
    events = []
    at = 0.0
    line = 1
    for prompt, dur, model in specs:
        events.append(_u(prompt, at, line, uuid=f"u{line}"))
        line += 1
        events.append(_a("ok", at + dur, line, model=model))
        line += 1
        at += dur + gap
    return events


def _summary(report):
    """The count/min/max/median/p95/mean values as a dict of strings."""
    toks = _line(report, "count:").split()
    return {k.rstrip(":"): v for k, v in zip(toks[::2], toks[1::2])}


_REPLY_BUCKETS = ["[0, 0.5s)", "[0.5s, 1s)", "[1s, 2s)", "[2s, 5s)",
                  "[5s, 10s)", "[10s, 30s)", "[30s, 2m)", "[2m, inf)"]


def _reply_buckets(report):
    counts = {}
    for ln in report.splitlines():
        stripped = ln.strip()
        for label in _REPLY_BUCKETS:
            if stripped.startswith(label):
                counts[label] = int(stripped[len(label):].split()[0])
    return counts


def test_reply_latency_summary_statistics_for_an_odd_count(tmp):
    events = _convo([(f"prompt {i}", i, "m1") for i in range(1, 6)])

    report = _PS.compute_reply_latency(events)

    # median = the middle of [1,2,3,4,5]; p95 index = round(0.95 * 4) = 4.
    assert _line(report, "count:") == (
        "count: 5   min: 1.00s   max: 5.00s   "
        "median: 3.00s   p95: 5.00s   mean: 3.00s")


def test_reply_latency_median_of_an_even_count_averages_the_middle_pair(tmp):
    events = _convo([(f"prompt {i}", i, "m1") for i in range(1, 5)])

    assert _summary(_PS.compute_reply_latency(events)) == {
        "count": "4", "min": "1.00s", "max": "4.00s",
        "median": "2.50s", "p95": "4.00s", "mean": "2.50s"}


def test_reply_latency_histogram_edges_land_in_the_opening_bucket(tmp):
    """Each bucket's lower bound lands in that bucket."""
    edges = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 120.0]
    events = _convo([(f"prompt {i}", edge, "m1")
                     for i, edge in enumerate(edges)], gap=300)

    counts = _reply_buckets(_PS.compute_reply_latency(events))

    assert counts == {"[0, 0.5s)": 0, "[0.5s, 1s)": 1, "[1s, 2s)": 1,
                      "[2s, 5s)": 1, "[5s, 10s)": 1, "[10s, 30s)": 1,
                      "[30s, 2m)": 1, "[2m, inf)": 1}, counts


def test_reply_latency_interrupt_terminates_but_does_not_anchor(tmp):
    """The interrupt stops the prompt's clock and starts none: listed, never counted."""
    events = _model_convo(_WORD_SPECS, "alpha") + [
        _u("refactor it now", 1000, 50, uuid="u50"),
        _u("[Request interrupted by user]", 1007, 51, uuid="u51"), _a("late reply", 1020, 52)]

    reports = [_PS.compute_reply_latency(events), _PS.compute_reply_latency_words(events, min_count=2),
               _PS.compute_reply_latency_word(events, "refactor")]

    assert _summary(reports[0])["count"] == "4" and _reply_buckets(reports[0])["[5s, 10s)"] == 0
    assert "(4 human-prompt replies across 1 model(s)" in reports[1], reports[1]
    assert _side(reports[2], 'WITH "refactor"') == (2, 10.0)
    for report in reports:
        assert "INTERRUPTED (listed, not counted):" in report, report
        assert re.search(r"L50 +7\.00s  \(interrupted\) refactor it now", report), report


def test_reply_latency_times_each_reply_from_its_last_user_text(tmp, monkeypatch, capsys):
    """An error stub, an empty-thinking first line, shell-command text, a skill's text mid-request."""
    def asst(at, req, block, **over):
        rec = _asst_rec("", at, f"a{at}", model="claude-opus-5-5", requestId=req, **over)
        rec["message"].update(id=req or "m0", content=[block])
        return rec
    stub = asst(5, "", {"type": "text", "text": "You've hit your session limit"}, isApiErrorMessage=True)
    stub["message"]["model"] = "<synthetic>"
    path = _jsonl(os.path.join(tmp, "s.jsonl"), [
        _user_rec("first question", 0, "u1"), stub, _user_rec("third question", 120, "u4"),
        asst(123, "r1", {"type": "thinking", "thinking": "", "signature": "sig"}),
        asst(130, "r1", {"type": "text", "text": "answer"}), _user_rec("<bash-input>ls</bash-input>", 200, "u5"),
        _user_rec("<bash-stdout>a</bash-stdout><bash-stderr></bash-stderr>", 201, "u6"),
        asst(204, "r2", {"type": "text", "text": "listed"}), _user_rec("fourth question", 300, "u7"),
        asst(302, "r3", {"type": "tool_use", "id": "t1", "name": "Skill", "input": {"skill": "x"}}),
        _user_rec([{"type": "tool_result", "tool_use_id": "t1", "content": "Launching skill: x"}], 303, "u8"),
        _user_rec([{"type": "text", "text": "Base directory for this skill: /x"}], 303.5, "u9"),
        asst(304, "r3", {"type": "text", "text": "loaded"})])
    monkeypatch.setattr(sys, "argv", ["parse_session.py", path, "--reply-latency", "--and",
                                      "--reply-latency-words", "--and", "--reply-latency-word", "question"])

    _PS.main()

    report = capsys.readouterr().out
    assert _summary(report)["count"] == "3", report
    assert [row.split()[2:4] for row in _section_rows(report, "SLOWEST 20:")[1:]] == [
        ["L3", "3.00s"], ["L7", "3.00s"], ["L9", "2.00s"]], report
    assert "(not enough samples: 2 human-prompt replies" in report, report
    assert _side(report, 'WITH "question"') == (2, 2.5)


def test_reply_latency_reads_images_and_usage_free_lines_from_the_file(tmp):
    """An image anchors unless replayed; a line with no usage or of an open request ends a wait untimed."""
    image, bare = _user_rec([_IMAGE], 0, "u1"), _asst_rec("", 30, "a2")
    del bare["message"]["usage"]
    path = _jsonl(os.path.join(tmp, "s.jsonl"), [
        image, _asst_rec("seen", 2, "a1"), _user_rec("next", 20, "u2"), bare, _asst_rec("late", 40, "a3"),
        _user_rec("mid", 45, "u3"), _asst_rec("more", 50, "a3"), _asst_rec("new", 55, "a5"),
        image, _asst_rec("after the replay", 60, "a4")])
    events, meta = _PS.extract_events(path)

    pairs = _PS._collect_reply_latency_pairs(events, None, None, None, meta)

    assert [(dur, ev["line"]) for dur, ev, _model in pairs] == [(2.0, 1)]


def test_reply_latency_ends_at_an_assistant_rate_limit_record_whatever_its_message_role(tmp):
    limit = {**_asst_rec("", 5, "a1", isApiErrorMessage=True, error="rate_limit"), "message": {"content": "x"}}
    path = _jsonl(os.path.join(tmp, "s.jsonl"), [_user_rec("p", 0, "u1"), limit, _asst_rec("ok", 7, "a2")])
    events, meta = _PS.extract_events(path)

    assert _PS._collect_reply_latency_pairs(events, None, None, None, meta) == []


def test_reply_latency_replayed_prompt_is_invisible(tmp):
    """A re-dispatch replays the user record (same uuid, ORIGINAL ts) later on."""
    def build(second_uuid):
        return [_u("original prompt", 0, 1, uuid="u1"),
                _a("reply", 2, 2),
                _u("original prompt", 0, 3, uuid=second_uuid),
                _a("much later reply", 100, 4)]

    replayed = _summary(_PS.compute_reply_latency(build("u1")))
    distinct = _summary(_PS.compute_reply_latency(build("u2")))

    assert replayed == {"count": "1", "min": "2.00s", "max": "2.00s",
                        "median": "2.00s", "p95": "2.00s", "mean": "2.00s"}
    # Control: with a distinct uuid the same events yield the 100s phantom.
    assert distinct["count"] == "2"
    assert distinct["max"] == "100.00s"


def test_reply_latency_a_later_prompt_supersedes_an_unanswered_one(tmp):
    """Only the prompt that was actually answered is measured."""
    events = [_u("first attempt", 0, 1, uuid="u1"),
              _u("second attempt", 3, 2, uuid="u2"),
              _a("reply", 10, 3)]

    report = _PS.compute_reply_latency(events)

    assert _summary(report)["count"] == "1"
    assert _summary(report)["max"] == "7.00s"
    assert "first attempt" not in report


def test_reply_latency_top_n_truncates_and_sorts_descending(tmp):
    events = _convo([(f"prompt {i}", i, "m1") for i in range(1, 6)])

    rows = _section_rows(
        _PS.compute_reply_latency(events, top_n=2), "SLOWEST 2:")[1:]

    assert len(rows) == 2, rows
    assert "5.00s" in rows[0] and "prompt 5" in rows[0], rows[0]
    assert "4.00s" in rows[1] and "prompt 4" in rows[1], rows[1]


def test_reply_latency_truncates_a_long_prompt_preview(tmp):
    events = _convo([("z" * 200, 3, "m1")])

    row = _section_rows(_PS.compute_reply_latency(events), "SLOWEST 20:")[1]

    assert "z" * 57 + "..." in row, row
    assert "z" * 58 not in row, row


def test_reply_latency_walk_steps_over_a_replayed_prompt(tmp):
    """A replay between a prompt and its reply does not supersede the prompt."""
    def build(fourth_uuid):
        return [_u("context prompt", 0, 1, uuid="B"),
                _a("ok", 1, 2),
                _u("real prompt", 2, 3, uuid="A"),
                _u("context prompt", 3, 4, uuid=fourth_uuid),
                _a("answer", 10, 5)]

    replayed = _PS.compute_reply_latency(build("B"))
    distinct = _PS.compute_reply_latency(build("C"))

    assert _summary(replayed)["count"] == "2"
    assert "8.00s  real prompt" in replayed, replayed
    # Control: a genuinely new prompt there DOES supersede, losing the 8s.
    assert "real prompt" not in distinct, distinct


def test_reply_latency_reports_nothing_for_an_empty_session(tmp):
    report = _PS.compute_reply_latency([])

    assert "(no timed replies)" in report
    assert report.startswith("REPLY LATENCY")


# --- _prompt_preview --------------------------------------------------------

def test_prompt_preview_stops_at_the_first_newline(tmp):
    assert _PS._prompt_preview("  hello world\nsecond line") == "hello world"


def test_prompt_preview_honours_the_limit(tmp):
    assert _PS._prompt_preview("x" * 150) == "x" * 100
    assert _PS._prompt_preview("abcdef", limit=3) == "abc"


def test_prompt_preview_rstrips_and_survives_empty_input(tmp):
    # A prompt whose first line is padding must not render as trailing space.
    assert _PS._prompt_preview("hi   \nthere") == "hi"
    assert _PS._prompt_preview("") == ""
    assert _PS._prompt_preview(None) == ""


# --- _word_effect_rows ------------------------------------------------------

def _wpairs(specs):
    return [(dur, {"detail": text}) for text, dur in specs]


_WORD_SPECS = [("refactor the parser", 10.0), ("refactor module", 10.0),
               ("document the parser", 2.0), ("document module", 2.0)]


def test_word_effect_rows_effect_is_with_mean_minus_without_mean(tmp):
    rows, count, mean = _PS._word_effect_rows(_wpairs(_WORD_SPECS), min_count=2)

    assert (count, mean) == (4, 6.0)
    by_word = {r[1]: r for r in rows}
    assert set(by_word) == {"refactor", "document", "parser", "module"}, by_word
    # refactor rides the two 10s prompts, so with=10, without=2, effect=+8.
    eff, _w, n, with_mean, without_mean, preview = by_word["refactor"]
    assert (eff, n, with_mean, without_mean) == (8.0, 2, 10.0, 2.0)
    assert preview == "refactor the parser"
    assert by_word["document"][0] == -8.0
    # parser and module split the fast and slow prompts evenly: no effect.
    assert by_word["parser"][0] == 0.0
    assert by_word["module"][0] == 0.0


def test_word_effect_rows_drops_a_word_below_min_count(tmp):
    rows, _count, _mean = _PS._word_effect_rows(_wpairs(_WORD_SPECS),
                                                min_count=3)

    assert rows == []


def test_word_effect_rows_drops_a_word_present_in_every_prompt(tmp):
    """A word in all N prompts has no 'without' side to contrast against."""
    pairs = _wpairs([("parser fast", 1.0), ("parser slow", 9.0)])

    words = {r[1] for r in _PS._word_effect_rows(pairs, min_count=1)[0]}

    assert "parser" not in words, words
    assert words == {"fast", "slow"}, words


def test_word_effect_rows_ignores_stopwords_and_numeric_tokens(tmp):
    pairs = _wpairs([("the parser 800px 71e3af8 alpha", 1.0),
                     ("the module alpha", 9.0)])

    words = {r[1] for r in _PS._word_effect_rows(pairs, min_count=1)[0]}

    assert words == {"parser", "module"}, words


def test_word_effect_rows_strips_an_injected_system_reminder(tmp):
    """A hook-injected reminder's words are the harness's, not the human's."""
    pairs = _wpairs([
        ("refactor parser <system-reminder>zebra quokka</system-reminder>", 1.0),
        ("document parser", 9.0)])

    words = {r[1] for r in _PS._word_effect_rows(pairs, min_count=1)[0]}

    assert "zebra" not in words and "quokka" not in words, words
    assert "refactor" in words, words


def test_word_effect_rows_counts_a_repeated_word_once_per_prompt(tmp):
    """Five mentions in one prompt are one observation."""
    pairs = _wpairs([("parser parser parser parser alpha", 1.0),
                     ("module alpha", 9.0)])

    by_word = {r[1]: r for r in _PS._word_effect_rows(pairs, min_count=1)[0]}

    assert by_word["parser"][2] == 1, by_word["parser"]


# --- compute_reply_latency_words --------------------------------------------

_WORD_ROW_RE = re.compile(
    r"^\s*([+-])\s*([\d.]+)s\s+(\S+)\s+n=(\d+)\s+([\d.]+)/\s*([\d.]+)s")


def _word_row(report, word):
    """(effect, n, with_mean, without_mean) from the row for `word`."""
    for ln in report.splitlines():
        m = _WORD_ROW_RE.match(ln)
        if m and m.group(3) == word:
            sign = 1.0 if m.group(1) == "+" else -1.0
            return (sign * float(m.group(2)), int(m.group(4)),
                    float(m.group(5)), float(m.group(6)))
    raise AssertionError(f"no word row for {word!r}:\n{report}")


def _word_rows(report):
    return {m.group(3) for m in
            (_WORD_ROW_RE.match(ln) for ln in report.splitlines()) if m}


def _model_convo(specs, model, start_line=1, start_at=0.0, gap=100):
    events = []
    at = start_at
    line = start_line
    for prompt, dur in specs:
        events.append(_u(prompt, at, line, uuid=f"u{line}"))
        line += 1
        events.append(_a("ok", at + dur, line, model=model))
        line += 1
        at += dur + gap
    return events


def test_reply_latency_words_needs_twice_min_count_samples(tmp):
    events = _model_convo(_WORD_SPECS[:3], "alpha")

    report = _PS.compute_reply_latency_words(events, min_count=2)

    assert ("(not enough samples: 3 human-prompt replies, "
            "need >= 4 for min_count=2)") in report, report


def test_reply_latency_words_reports_effects_within_a_model(tmp):
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_words(events, min_count=2)

    assert ("### alpha  —  4 replies, mean 6.00s, 4 words qualified"
            in report), report
    assert _word_row(report, "refactor") == (8.0, 2, 10.0, 2.0)
    assert _word_row(report, "document") == (-8.0, 2, 2.0, 10.0)


def test_reply_latency_words_omits_stopwords_from_the_ranking(tmp):
    """'the' meets min_count and is dropped only as a stopword."""
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_words(events, min_count=2)

    assert _word_rows(report) == {"refactor", "document", "parser", "module"}


def test_reply_latency_words_splits_by_model_and_skips_thin_ones(tmp):
    alpha = _model_convo(_WORD_SPECS, "alpha")
    beta = _model_convo(_WORD_SPECS[:2], "beta", start_line=100,
                        start_at=10000.0)

    report = _PS.compute_reply_latency_words(alpha + beta, min_count=2)

    assert ("(6 human-prompt replies across 2 model(s); effect computed "
            "WITHIN each model, min_count=2)") in report, report
    assert "### alpha" in report, report
    assert "### beta" not in report, report
    assert ("(skipped 1 model(s) with < 4 human-prompt replies: beta [2])"
            in report), report


def test_reply_latency_words_excludes_synthetic_anchors(tmp):
    """A task-notification is a measured reply but not a human prompt."""
    events = _model_convo(_WORD_SPECS, "alpha")
    events += _model_convo([("<task-notification>done</task-notification>", 3.0)],
                           "alpha", start_line=100, start_at=10000.0)

    assert _summary(_PS.compute_reply_latency(events))["count"] == "5"
    assert "(4 human-prompt replies across 1 model(s)" in \
        _PS.compute_reply_latency_words(events, min_count=2)


def test_reply_latency_words_top_n_truncates_each_direction(tmp):
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_words(events, top_n=1, min_count=2)

    # The two sub-tables have no blank line between them: split on headers.
    lines = report.splitlines()
    start = next(i for i, ln in enumerate(lines)
                 if ln.strip() == "-> SLOWER (top 1):")
    middle = next(i for i, ln in enumerate(lines)
                  if ln.strip() == "-> FASTER (top 1):")
    picked = [[m.group(3) for m in
               (_WORD_ROW_RE.match(ln) for ln in chunk) if m]
              for chunk in (lines[start:middle], lines[middle:])]
    # Four words qualified; top_n=1 keeps only the extreme of each direction.
    assert picked == [["refactor"], ["document"]], picked


def test_reply_latency_words_reports_no_qualifying_words(tmp):
    """Every word appears in every prompt, so nothing has a contrast."""
    events = _model_convo([("parser run", float(i)) for i in range(1, 5)],
                          "alpha")

    report = _PS.compute_reply_latency_words(events, min_count=2)

    assert "(no words reached min_count=2)" in report, report


# --- compute_reply_latency_word ---------------------------------------------

def _side(report, prefix):
    """(n, mean) from a `WITH "x":` / `WITHOUT       :` line."""
    ln = _line(report, prefix)
    return (int(re.search(r"n=(\d+)", ln).group(1)),
            float(re.search(r"mean=\s*([\d.]+)s", ln).group(1)))


def test_reply_latency_word_splits_with_and_without(tmp):
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_word(events, "refactor")

    assert _side(report, 'WITH "refactor"') == (2, 10.0)
    assert _side(report, "WITHOUT") == (2, 2.0)
    assert "effect        :  +8.00s (slower with the word)" in report, report
    assert '(total: "refactor" appeared in 2 human prompt(s))' in report


def test_reply_latency_word_reports_a_faster_word(tmp):
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_word(events, "document")

    assert "effect        :  -8.00s (faster with the word)" in report, report


def test_reply_latency_word_applies_no_stopword_filter(tmp):
    """The ranking drops 'the'; an explicitly requested word is matched anyway."""
    events = _model_convo(_WORD_SPECS, "alpha")

    assert "the" not in _word_rows(
        _PS.compute_reply_latency_words(events, min_count=2))
    assert _side(_PS.compute_reply_latency_word(events, "the"),
                 'WITH "the"') == (2, 6.0)


def test_reply_latency_word_matches_whole_tokens_only(tmp):
    """'parse' must not match the token 'parser'."""
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_word(events, "parse")

    assert '(word "parse" did not appear in any human prompt)' in report


def test_reply_latency_word_normalises_case_and_padding(tmp):
    events = _model_convo(_WORD_SPECS, "alpha")

    report = _PS.compute_reply_latency_word(events, "  REFACTOR  ")

    assert _side(report, 'WITH "refactor"') == (2, 10.0)


def test_reply_latency_word_rejects_an_empty_word(tmp):
    report = _PS.compute_reply_latency_word(_model_convo(_WORD_SPECS, "alpha"), "")

    assert "(no word given)" in report


def test_reply_latency_word_reports_no_human_prompts(tmp):
    events = _model_convo([("<system-reminder>x</system-reminder>", 1.0)],
                          "alpha")

    assert "(no human-prompt replies)" in \
        _PS.compute_reply_latency_word(events, "parser")


def test_reply_latency_word_caps_examples_at_three(tmp):
    events = _model_convo([(f"parser run {i}", float(i)) for i in range(1, 6)],
                          "alpha")

    report = _PS.compute_reply_latency_word(events, "parser")

    assert len([ln for ln in report.splitlines() if "e.g. [" in ln]) == 3


# --- src_paths / after / before ---------------------------------------------

def _jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    return path


def _user_rec(text, at, uuid):
    return {"type": "user", "uuid": uuid, "timestamp": _ts(at),
            "message": {"role": "user", "content": text}}


def _asst_rec(text, at, uuid, model="m1", **over):
    return {"type": "assistant", "uuid": uuid, "timestamp": _ts(at), "requestId": "req-" + uuid,
            "message": {"role": "assistant", "model": model, "usage": {"output_tokens": 1},
                        "content": [{"type": "text", "text": text}]}, **over}


def _pair_file(tmp, name, prompts):
    """A session file holding one user/assistant pair per (prompt, at, dur)."""
    records = []
    for i, (prompt, at, dur) in enumerate(prompts):
        records.append(_user_rec(prompt, at, f"{name}-u{i}"))
        records.append(_asst_rec("ok", at + dur, f"{name}-a{i}"))
    return _jsonl(os.path.join(tmp, name), records)


def test_reply_latency_reads_multiple_src_paths(tmp):
    """Two source files: pairs come from the files, not the caller's `events`."""
    file_a = _pair_file(tmp, "a.jsonl", [("first", 0, 2)])
    file_b = _pair_file(tmp, "b.jsonl", [("second", 3600, 3)])

    report = _PS.compute_reply_latency([], src_paths=[file_a, file_b])

    assert _summary(report) == {
        "count": "2", "min": "2.00s", "max": "3.00s",
        "median": "2.50s", "p95": "3.00s", "mean": "2.50s"}


def test_reply_latency_never_bridges_across_session_files(tmp):
    """A's unanswered prompt never pairs with B's assistant event an hour later."""
    file_a = _jsonl(os.path.join(tmp, "a.jsonl"),
                    [_user_rec("dangling prompt", 0, "a-u0")])
    file_b = _jsonl(os.path.join(tmp, "b.jsonl"),
                    [_asst_rec("unrelated", 3600, "b-a0")])

    report = _PS.compute_reply_latency([], src_paths=[file_a, file_b])

    assert "(no timed replies)" in report
    assert "3600.00s" not in report


def test_reply_latency_after_and_before_scope_each_file(tmp):
    # The 12:59:50 prompt's reply lands after 13:00: neither window keeps that pair.
    file_a = _pair_file(tmp, "a.jsonl", [("early", 0, 2), ("straddles", 3590, 20), ("late", 7200, 5)])
    file_b = _pair_file(tmp, "b.jsonl", [("later still", 10800, 1)])
    paths = [file_a, file_b]

    unfiltered = _PS.compute_reply_latency([], src_paths=paths)
    after = _PS.compute_reply_latency([], src_paths=paths,
                                      after="2026-07-30T13:00:00")
    before = _PS.compute_reply_latency([], src_paths=paths,
                                       before="2026-07-30T13:00:00")

    assert _summary(unfiltered)["count"] == "4"
    # base is 12:00:00Z, so only the 14:00 and 15:00 pairs survive `after`.
    assert _summary(after)["count"] == "2"
    assert _summary(after)["max"] == "5.00s"
    assert _summary(before) == {
        "count": "1", "min": "2.00s", "max": "2.00s",
        "median": "2.00s", "p95": "2.00s", "mean": "2.00s"}


def test_reply_latency_skips_an_unreadable_src_path(tmp):
    """A removed file in the corpus does not raise out of the report."""
    file_a = _pair_file(tmp, "a.jsonl", [("first", 0, 2)])
    missing = os.path.join(tmp, "gone.jsonl")

    report = _PS.compute_reply_latency([], src_paths=[file_a, missing])

    assert _summary(report)["count"] == "1"


def test_reply_latency_single_src_path_uses_the_event_list(tmp):
    """One source file: the already-filtered `events` win over a re-read."""
    file_a = _pair_file(tmp, "a.jsonl", [("from the file", 0, 99)])
    events = _convo([("from the list", 4, "m1")])

    report = _PS.compute_reply_latency(events, src_paths=[file_a])

    assert _summary(report)["max"] == "4.00s"
    assert "from the file" not in report


def test_collect_reply_latency_pairs_dispatches_on_path_count(tmp):
    file_a = _pair_file(tmp, "a.jsonl", [("from the file", 0, 8)])
    file_b = _pair_file(tmp, "b.jsonl", [("also file", 3600, 6)])
    events = _convo([("from the list", 4, "m1")])

    one = _PS._collect_reply_latency_pairs(events, [file_a], None, None)
    two = _PS._collect_reply_latency_pairs(events, [file_a, file_b], None, None)

    assert [d for d, _, _ in one] == [4.0]
    assert sorted(d for d, _, _ in two) == [6.0, 8.0]


def test_reply_latency_tags_the_responding_model_from_the_file(tmp):
    file_a = _pair_file(tmp, "a.jsonl", [("refactor the parser", 0, 10),
                                         ("refactor module", 200, 10),
                                         ("document the parser", 400, 2),
                                         ("document module", 600, 2)])
    file_b = _pair_file(tmp, "b.jsonl", [("refactor the parser", 5000, 1)])

    report = _PS.compute_reply_latency_words([], min_count=2,
                                             src_paths=[file_a, file_b])

    assert "### m1  —  5 replies" in report, report


# --- _top_turns_table -------------------------------------------------------

def _turn_row(**over):
    row = {"first_ts": _ts(0), "first_line": 1, "requestId": "req",
           "cost": 0.0, "output": 0, "read": 0, "create": 0,
           "eph1h": 0, "eph5": 0, "fresh": 0}
    row.update(over)
    return row


def test_top_turns_table_sorts_descending_by_the_named_key(tmp):
    rows = [_turn_row(requestId="r5", output=5),
            _turn_row(requestId="r30", output=30),
            _turn_row(requestId="r10", output=10)]

    out = _PS._top_turns_table("TOP", rows, "output", ["output"])

    assert [ln.split()[3] for ln in out[3:]] == ["r30", "r10", "r5"], out


def test_top_turns_table_sorts_by_the_key_it_was_given_not_the_first_column(tmp):
    """The sort key and the displayed columns are independent arguments."""
    rows = [_turn_row(requestId="a", output=100, read=1),
            _turn_row(requestId="b", output=1, read=100)]

    out = _PS._top_turns_table("TOP", rows, "read", ["output", "c_read"])

    assert [ln.split()[3] for ln in out[3:]] == ["b", "a"], out


def test_top_turns_table_truncates_to_ten_rows(tmp):
    rows = [_turn_row(requestId=f"r{i}", output=i) for i in range(15)]

    out = _PS._top_turns_table("TOP", rows, "output", ["output"])

    assert len(out) == 13, out          # blank, title, header, 10 data rows
    assert out[3].split()[3] == "r14"
    assert out[-1].split()[3] == "r5"


def test_top_turns_table_returns_nothing_for_no_rows(tmp):
    assert _PS._top_turns_table("TOP", [], "output", ["output"]) == []


def test_top_turns_table_positive_guard_suppresses_an_all_zero_table(tmp):
    """A table of zeros is noise, kept out of the report."""
    rows = [_turn_row(requestId="r", output=0)]

    assert _PS._top_turns_table("TOP", rows, "output", ["output"],
                                require_positive_top=True) == []
    assert _PS._top_turns_table("TOP", rows, "output", ["output"]) != []


def test_top_turns_table_positive_guard_passes_on_a_positive_top(tmp):
    rows = [_turn_row(requestId="r", output=1), _turn_row(requestId="z")]

    out = _PS._top_turns_table("TOP", rows, "output", ["output"],
                               require_positive_top=True)

    assert len(out) == 5, out


def test_top_turns_table_renders_columns_in_the_requested_order(tmp):
    rows = [_turn_row(requestId="r", read=7, fresh=9)]

    out = _PS._top_turns_table("TOP", rows, "read", ["c_read", "fresh"])

    header = out[2].split()
    assert header[3:] == ["c_read", "fresh", "$"], header
    assert out[3].split()[4:6] == ["7", "9"], out[3]


def test_top_turns_table_groups_thousands_and_formats_cost(tmp):
    rows = [_turn_row(requestId="r", read=1234567, cost=0.5)]

    out = _PS._top_turns_table("TOP", rows, "read", ["c_read"])

    assert "1,234,567" in out[3], out[3]
    assert "$ 0.500" in out[3], out[3]


# --- compute_turns ----------------------------------------------------------

def _usage_meta(uuid, line, at, **usage):
    return {"type": "assistant_usage", "uuid": uuid, "line": line,
            "ts": _ts(at), "model": "m1", "requestId": "req-" + uuid,
            "usage": usage}


def _turn_meta(parent, line, at, duration_ms, messages=None):
    return {"type": "system", "subtype": "turn_duration", "line": line,
            "ts": _ts(at),
            "raw": {"parentUuid": parent, "durationMs": duration_ms,
                    "messageCount": messages}}


def _turn_rows(report):
    """Whitespace-split data rows of the TURNS table."""
    return [ln.split() for ln in report.splitlines()
            if ln.startswith("  2026-")]


def test_turns_reports_the_absence_of_turn_duration_records(tmp):
    report = _PS.compute_turns([], [])

    assert "(no system/turn_duration records found" in report
    assert "--context-growth" in report, "the report must name the alternative"


def test_turns_joins_usage_by_parent_uuid(tmp):
    meta = [_usage_meta("a1", 1, 0, input_tokens=100,
                        cache_creation_input_tokens=200,
                        cache_read_input_tokens=700, output_tokens=42),
            _turn_meta("a1", 2, 1, 1500, messages=7)]

    report = _PS.compute_turns([], meta)

    assert _line(report, "Total turns:") == \
        "Total turns: 1  total compute: 1.5s"
    # date, time, L#, durMs, msgs, requestId, input, output
    assert _turn_rows(report) == [
        ["2026-07-30", "12:00:01", "L2", "1500", "7", "req-a1", "1,000", "42"]]


def test_turns_sorts_by_duration_descending(tmp):
    meta = []
    for i, ms in enumerate([100, 5000, 900], start=1):
        meta.append(_usage_meta(f"a{i}", i * 2 - 1, i, output_tokens=i))
        meta.append(_turn_meta(f"a{i}", i * 2, i, ms))

    rows = _turn_rows(_PS.compute_turns([], meta))

    assert [r[3] for r in rows] == ["5000", "900", "100"], rows


def test_turns_totals_compute_time_across_turns(tmp):
    meta = [_usage_meta("a1", 1, 0), _turn_meta("a1", 2, 0, 1500),
            _usage_meta("a2", 3, 1), _turn_meta("a2", 4, 1, 2500)]

    assert _line(_PS.compute_turns([], meta), "Total turns:") == \
        "Total turns: 2  total compute: 4.0s"


def test_turns_survives_a_turn_with_no_matching_usage(tmp):
    """A turn whose parent record is missing still reports its duration."""
    report = _PS.compute_turns([], [_turn_meta("nobody", 1, 0, 1500)])

    rows = _turn_rows(report)
    assert len(rows) == 1, rows
    # requestId renders empty, so the row splits to 7 tokens ending 0 / 0.
    assert rows[0] == ["2026-07-30", "12:00:00", "L1", "1500", "0", "0", "0"]


def test_turns_defaults_a_missing_duration_to_zero(tmp):
    meta = [{"type": "system", "subtype": "turn_duration", "line": 1,
             "ts": _ts(0), "raw": {"parentUuid": "a1"}}]

    assert _line(_PS.compute_turns([], meta), "Total turns:") == \
        "Total turns: 1  total compute: 0.0s"


def test_turns_ignores_other_system_subtypes(tmp):
    meta = [{"type": "system", "subtype": "something_else", "line": 1,
             "ts": _ts(0), "raw": {}}]

    assert "(no system/turn_duration records found" in _PS.compute_turns([], meta)


# --- compute_context_growth -------------------------------------------------

def _growth_usage(line, at, fresh=0, create=0, read=0, output=0,
                  model="m1", **extra):
    usage = {"input_tokens": fresh, "cache_creation_input_tokens": create,
             "cache_read_input_tokens": read, "output_tokens": output}
    usage.update(extra)
    return {"type": "assistant_usage", "line": line, "ts": _ts(at),
            "model": model, "usage": usage}


def _growth_rows(report):
    return [ln.split() for ln in report.splitlines()
            if re.match(r"^\s+\d+\s+2026-", ln)]


def test_context_growth_reports_the_absence_of_usage_records(tmp):
    assert "(no assistant_usage records found)" in \
        _PS.compute_context_growth([], [])


def test_context_growth_numbers_turns_and_reports_the_delta(tmp):
    """Input is fresh + cache-create + cache-read."""
    events = [_u("one", 0, 1), _u("two", 2, 3), _u("three", 4, 5)]
    meta = [_growth_usage(2, 1, fresh=7, create=93, read=900, output=10),
            _growth_usage(4, 3, read=3000, output=20),
            _growth_usage(6, 5, read=3500, output=30)]

    report = _PS.compute_context_growth(events, meta)

    rows = _growth_rows(report)
    assert [(r[0], r[3], r[4], r[5], r[6]) for r in rows] == [
        ("1", "L2", "1,000", "10", "+1,000"),
        ("2", "L4", "3,000", "20", "+2,000"),
        ("3", "L6", "3,500", "30", "+500")], rows
    assert _line(report, "Total:") == \
        "Total: 3 turns, final context: 3,500 input tokens"


def test_context_growth_skips_synthetic_usage_records(tmp):
    """A zero-usage `<synthetic>` record never stands for its turn."""
    events = [_u("one", 0, 1)]
    real = _growth_usage(2, 1, read=5000)
    synthetic = _growth_usage(3, 2, model="<synthetic>")

    with_synthetic = _PS.compute_context_growth(events, [real, synthetic])
    without = _PS.compute_context_growth(events, [real])

    assert _line(with_synthetic, "Total:") == _line(without, "Total:")
    assert _line(without, "Total:") == \
        "Total: 1 turns, final context: 5,000 input tokens"


def test_context_growth_drops_zero_input_turns_without_corrupting_deltas(tmp):
    """A 0-input turn would make the next turn's whole context its delta."""
    events = [_u("one", 0, 1), _u("two", 2, 3), _u("three", 4, 5)]
    meta = [_growth_usage(2, 1, read=1000), _growth_usage(4, 3),
            _growth_usage(6, 5, read=1500)]

    report = _PS.compute_context_growth(events, meta)

    rows = _growth_rows(report)
    assert [(r[4], r[6]) for r in rows] == [("1,000", "+1,000"),
                                            ("1,500", "+500")], rows
    assert "+1,500" not in report, report
    assert "(no turns with usage data)" in \
        _PS.compute_context_growth(events[:1], [_growth_usage(2, 1)])


@pytest.mark.parametrize("iterations, context", [
    ([{"cache_read_input_tokens": 1000}] * 2, "1,000"),  # the peak sub-call, not the rollup
    ([{"cache_read_input_tokens": 5}], "2,000"),  # one iteration is not a multi-call turn
    ([], "2,000")])
def test_context_growth_takes_the_peak_of_several_iterations(tmp, iterations, context):
    meta = [_growth_usage(2, 1, read=2000, iterations=iterations)]

    assert _growth_rows(_PS.compute_context_growth([_u("one", 0, 1)], meta))[0][4] == context


def test_context_growth_ignores_meta_events_that_are_not_usage(tmp):
    """Only assistant_usage meta events have tokens to plot."""
    events = [_u("one", 0, 1)]
    meta = [{"type": "system", "subtype": "turn_duration", "line": 2,
             "ts": _ts(0), "raw": {}},
            {"type": "attachment", "line": 3, "ts": _ts(0), "raw": {}},
            _growth_usage(4, 1, read=1000)]

    assert _line(_PS.compute_context_growth(events, meta), "Total:") == \
        "Total: 1 turns, final context: 1,000 input tokens"


def test_context_growth_walks_usage_records_in_line_order(tmp):
    """Line order splits the turns, whatever order the timestamps give."""
    events = [_u("one", 0, 1), _u("two", 2, 3)]
    meta = [_growth_usage(4, 1, read=2000), _growth_usage(2, 3, read=1000)]

    rows = _growth_rows(_PS.compute_context_growth(events, meta))

    assert [(r[3], r[4]) for r in rows] == [("L2", "1,000"), ("L4", "2,000")], rows


# --- prompt gate: the turn boundaries and the --stats prompt count ----------

_IMAGE = {"type": "image", "source": {"type": "base64", "data": "AAAA"}}


@pytest.mark.parametrize("content_or_record, is_prompt", [
    ("fix the bug", True),
    (" \n<task-notification><task-id>b1</task-id></task-notification>", False),
    ("<bash-input>ls</bash-input>", False),
    ("<pasted_content>a human paste</pasted_content>", True),
    ('<pasted_content source="clip">a human paste', True),
    ("\u3000<tag attr>data", False),
    ("\u200b<tag>data", True),
    ("<3 this", True),
    ("<tag never closed", True),
    (" \n", False),
    ("[Request interrupted by user]", False),
    ([_IMAGE], True),
    ([{"type": "tool_result", "tool_use_id": "t", "content": [_IMAGE]}], False),
    ([{"type": "text", "text": "<system-reminder>r</system-reminder>"},
      {"type": "text", "text": "and this"}], True),
    ([{"type": "text", "text": "[Request interrupted by user for tool use]"}], False),
    ([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}, _IMAGE], True),
    ({**_user_rec("hi", 0, "u1"), "type": "assistant"}, True),  # a record is a message by type,
    ({**_user_rec("hi", 0, "u1"), "type": "summary"}, False),  # a user record by role
])
def test_prompt_gate_admits_human_text_and_images_only(tmp, content_or_record, is_prompt):
    rec = content_or_record if isinstance(content_or_record, dict) else _user_rec(content_or_record, 0, "u1")
    path = _jsonl(os.path.join(tmp, "gate.jsonl"), [rec])

    events, meta = _PS.extract_events(path)

    assert _PS._is_prompt_record(rec) is is_prompt
    assert len(_PS._prompt_lines(events, meta)) == is_prompt, (events, meta)


def _usage_rec(at, uuid, read):
    rec = _asst_rec("ok", at, uuid)
    rec["message"]["usage"] = {"input_tokens": 100, "cache_read_input_tokens": read, "output_tokens": 5}
    return rec


def test_context_growth_splits_turns_at_prompts_and_stats_counts_them(tmp):
    """A turn's size is its last call before the next prompt: L4, not L2."""
    notification = _user_rec("<task-notification><task-id>b1</task-id>"
                             "<status>completed</status></task-notification>", 60, "u2")
    path = _jsonl(os.path.join(tmp, "prompts.jsonl"), [
        _user_rec("fix the bug", 0, "u1"), _usage_rec(2, "a1", 1000), notification,
        _usage_rec(62, "a2", 1500), _user_rec([_IMAGE], 120, "u3"), _usage_rec(122, "a3", 2000)])

    events, meta = _PS.extract_events(path)

    rows = _growth_rows(_PS.compute_context_growth(events, meta))
    assert [(r[3], r[4], r[6]) for r in rows] == [
        ("L4", "1,600", "+1,600"), ("L6", "2,100", "+500")], rows
    stats = _PS.compute_stats(events, meta)
    assert "Prompts:    2" in stats and "User msgs:  2" in stats, stats


def test_a_directory_counts_each_files_prompts_despite_the_uuid_dedup(tmp):
    """A replayed record and another file's copy of a record both still count."""
    main = _jsonl(os.path.join(tmp, "main.jsonl"), [
        _user_rec("one", 0, "u1"), _usage_rec(1, "a1", 10), _user_rec("one", 0, "u1"),
        _user_rec("two", 2, "u2")])
    sub = _jsonl(os.path.join(tmp, "sub.jsonl"), [_user_rec("two", 2, "u2"),
                                                  _user_rec("look", 3, "s1")])
    seen = set()

    walked = [sorted(_PS._prompt_lines(*_PS.extract_events(path, seen_uuids=dedup)))
              for path, dedup in ((main, None), (main, seen), (sub, seen))]

    assert walked == [[1, 3, 4], [1, 3, 4], [1, 2]], walked


def test_a_directory_scopes_each_files_context_growth_by_time(tmp):
    path = _jsonl(os.path.join(tmp, "s.jsonl"), [_user_rec("one", 0, "u1"), _usage_rec(2, "a1", 1000),
                                                 _user_rec("two", 60, "u2"), _usage_rec(62, "a2", 3000)])

    rows = _growth_rows(_PS._context_growth_per_file([path], _ts(30), None))

    assert [(r[3], r[4], r[6]) for r in rows] == [("L4", "3,100", "+3,100")], rows


# --- --stats: the request span ----------------------------------------------

@pytest.mark.parametrize("records, span", [
    ([_asst_rec("one", 5, "a1"), _asst_rec("two", 65, "a2")], ("12:00:05", "12:01:05", "1m 0s")),
    ([_asst_rec("one", 5, "a1"), _asst_rec("two", 20, "a2"), _asst_rec("more", 70, "a3", requestId="req-a1")],
     ("12:00:05", "12:00:20", "0m 15s")),  # a merged request carries its first line's time
    ([_asst_rec("one", 5, "a1"), _asst_rec("busy", 65, "a2", isApiErrorMessage=True, error="overloaded"),
      _asst_rec("No response requested.", 200, "a3", model="<synthetic>"),
      _asst_rec("limit", 250, "a4", isApiErrorMessage=True, error="rate_limit")], ("12:00:05", "12:01:05", "1m 0s")),
    ([_asst_rec("one", 5, "a1"), _asst_rec("two", 65.5, "a2")], ("12:00:05", "12:01:05", "1m 1s")),  # half rounds up
    ([_asst_rec("late", 65.4, "a1"), _asst_rec("early", 5, "a2"), {**_asst_rec("no ts", 99, "a3"), "timestamp": ""}],
     ("12:00:05", "12:01:05", "1m 0s")),
    ([_asst_rec("stub", 5, "a1", model="<synthetic>")], None),
])
def test_stats_reports_the_request_span_beside_the_event_span(tmp, records, span):
    path = _jsonl(os.path.join(tmp, "span.jsonl"), [_user_rec("start", 0, "u1"), *records, _user_rec("thanks", 300, "u2")])

    stats = _PS.compute_stats(*_PS.extract_events(path))

    assert "\nDuration:   5m 0s  (wall, event span)\n" in stats, stats
    want = [f"Req start:  2026-07-30 {span[0]} UTC", f"Req end:    2026-07-30 {span[1]} UTC",
            f"Req span:   {span[2]}  (wall, request span)"] if span else []
    assert [line for line in stats.splitlines() if line.startswith("Req ")] == want, stats
