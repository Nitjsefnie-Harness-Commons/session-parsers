"""Suite for parse_wire.py — the Kimi wire.jsonl parser.

A wrong count looks plausible, so the arithmetic on these synthetic records is
hand-computed and exact.
"""

# The leading-underscore helpers ARE the units here: naming them is the point.
# pylint: disable=protected-access
import json
import lzma
import os

import _util
import pytest

_PW = _util.load(_util.script("parse_wire.py"))

# A fixed instant past every rate cutoff, in kimi-code's milliseconds.
T0_MS = 1_784_300_000_000


def _write(tmp, records, name="wire.jsonl"):
    """Write records as one JSON object per line and return the path."""
    return _util.write_jsonl(os.path.join(tmp, name), records)


def _kc_meta(ts_ms=T0_MS):
    return {"type": "metadata", "created_at": ts_ms,
            "protocol_version": "1.1"}


def _loop(ts_ms, event):
    return {"type": "context.append_loop_event", "time": ts_ms,
            "event": event}


def _usage_record(ts_ms, model, **usage):
    return {"type": "usage.record", "time": ts_ms, "model": model,
            "usage": usage}


def _legacy(ts, msg_type, payload):
    return {"timestamp": ts,
            "message": {"type": msg_type, "payload": payload}}


def _types(evs):
    return [e["type"] for e in evs]


def _total(report):
    for line in report.splitlines():
        if line.strip().startswith("TOTAL"):
            return float(line.split("$")[1])
    raise AssertionError(f"no TOTAL line in report:\n{report}")


def _category_cost(report, label):
    for line in report.splitlines():
        if line.strip().startswith(label):
            return float(line.split("$")[1].split()[0])
    raise AssertionError(f"no {label!r} cost line in report:\n{report}")


# ------------------------------------------------- kimi-code tool results
@pytest.mark.parametrize("result, text", [
    (None, ""), ({}, ""), ({"isError": True}, ""),  # an absent result or output is empty, not the text None
    ({"output": "txt"}, "txt"), ({"output": [{"text": "a"}, {"text": "b"}]}, "a\nb"),
    ({"output": ["a", 7]}, "a\n7"),  # a non-dict element is shown rather than dropped
    ("boom", "boom"), (7, "7")])  # the stringify branch stays for unexpected shapes
def test_a_tool_result_renders_by_its_shape(result, text):
    assert _PW._kc_result_detail(result) == text


# ------------------------------------------------------ format detection
def test_metadata_alone_separates_the_two_formats(tmp):
    """`created_at` is the only field that tells the two metadata lines apart."""
    assert _PW._detect_format([json.dumps(_kc_meta()) + "\n"]) == "kimi-code"
    assert _PW._detect_format(
        [json.dumps({"type": "metadata", "session_id": "s"}) + "\n"]) == "legacy"


def test_envelope_and_message_types_decide_when_metadata_is_absent(tmp):
    kc = json.dumps({"type": "usage.record", "time": T0_MS}) + "\n"
    legacy = json.dumps(_legacy("2026-06-01T10:00:00Z", "ToolCall", {})) + "\n"
    assert _PW._detect_format([kc]) == "kimi-code"
    assert _PW._detect_format([legacy]) == "legacy"
    # Blank and undecidable lines are skipped, not treated as a verdict.
    assert _PW._detect_format(["\n", "  \n", '{"type": []}', '{"timestamp": 1, "message": "x"}', '{"timestamp": 1, "message": {"type": []}}', kc]) == "kimi-code"
    assert _PW._detect_format([]) == "legacy"


# ----------------------------------------------- kimi-code event extraction
def test_kimi_code_extracts_every_event_type_it_recognises(tmp):
    path = _write(tmp, [
        _kc_meta(),
        {"type": "turn.prompt", "time": T0_MS + 1000,
         "input": [{"type": "text", "text": "hello"}]},
        {"type": "turn.steer", "time": T0_MS + 2000,
         "input": [{"type": "text", "text": "stop"}]},
        _loop(T0_MS + 3000, {"type": "step.begin", "turnId": "t1", "step": 1}),
        _loop(T0_MS + 4000, {"type": "content.part", "turnId": "t1",
                             "part": {"type": "think", "think": "hmm"}}),
        _loop(T0_MS + 5000, {"type": "content.part", "turnId": "t1",
                             "part": {"type": "text", "text": "answering"}}),
        _loop(T0_MS + 6000, {"type": "tool.call", "turnId": "t1",
                             "name": "Shell", "toolCallId": "c1",
                             "args": {"command": "ls"}}),
        _loop(T0_MS + 7000, {"type": "tool.result", "turnId": "t1",
                             "toolCallId": "c1",
                             "result": {"output": "a.txt"}}),
        _loop(T0_MS + 8000, {"type": "step.end", "turnId": "t1",
                             "finishReason": "stop"}),
    ])
    events, meta = _PW.extract_events(path)

    assert _types(events) == ["user_message", "steer_input", "thinking",
                              "assistant_text", "tool_call", "tool_result"]
    assert events[0]["detail"] == "hello"
    assert events[2]["detail"] == "hmm"
    assert events[4]["tool_name"] == "Shell"
    assert events[4]["tool_input"] == {"command": "ls"}
    assert events[5]["detail"] == "a.txt"
    assert events[5]["is_error"] is False
    # Milliseconds in, seconds out.
    assert events[0]["ts"] == (T0_MS + 1000) / 1000.0
    assert all(e["src"] == path for e in events)
    # The prompt, the steer and the new turnId each open a turn.
    assert _types(meta) == ["metadata", *["turn_begin", "turn_end"] * 2, "turn_begin",
                            "step_begin", "step_end", "turn_end"]


def test_appended_messages_split_into_text_and_tool_calls(tmp):
    path = _write(tmp, [
        _kc_meta(),
        {"type": "context.append_message", "time": T0_MS,
         "message": {"role": "user",
                     "content": [{"type": "text", "text": "do it"}]}},
        {"type": "context.append_message", "time": T0_MS,
         "message": {"role": "assistant",
                     "content": [{"type": "text", "text": "on it"}],
                     "toolCalls": [
                         {"type": "function", "id": "c1", "name": "Shell",
                          "arguments": '{"command": "ls"}'},
                         {"type": "function", "id": "c2",
                          "function": {"name": "ReadFile",
                                       "arguments": '{"path": "/tmp/x"}'}}]}},
        {"type": "context.append_message", "time": T0_MS,
         "message": {"role": "tool", "toolCallId": "c1", "isError": True,
                     "content": [{"type": "text", "text": "boom"}]}},
    ])
    events, _meta = _PW.extract_events(path)

    assert _types(events) == ["user_message", "assistant_text", "tool_call",
                              "tool_call", "tool_result"]
    # v1.1 flat shape and v1.0 nested shape must both resolve.
    assert [(e["tool_name"], e["tool_call_id"], e["tool_input"])
            for e in events if e["type"] == "tool_call"] == [
        ("Shell", "c1", {"command": "ls"}),
        ("ReadFile", "c2", {"path": "/tmp/x"})]
    assert events[4]["is_error"] is True
    assert events[4]["detail"] == "boom"


def test_media_parts_and_unknown_loop_events_are_kept(tmp):
    path = _write(tmp, [
        _kc_meta(),
        _loop(T0_MS, {"type": "content.part", "turnId": "t1",
                      "part": {"type": "image_url",
                               "image_url": {"url": "https://x/y.png"}}}),
        _loop(T0_MS, {"type": "goal.update", "turnId": "t1"}),
        {"type": "goal.set", "time": T0_MS, "goal": "ship"},
    ])
    events, meta = _PW.extract_events(path)

    assert _types(events) == ["media"]
    assert "https://x/y.png" in events[0]["detail"]
    # An unrecognised record is filed, never dropped.
    assert _types(meta) == ["metadata", "loop_goal.update", "goal.set"]


def test_tool_call_arguments_survive_every_shape_they_arrive_in(tmp):
    assert _PW._kc_args_to_input(None) == {}
    assert _PW._kc_args_to_input("") == {}
    assert _PW._kc_args_to_input({"a": 1}) == {"a": 1}
    assert _PW._kc_args_to_input('{"a": 1}') == {"a": 1}
    # Unparseable arguments are preserved verbatim rather than discarded.
    assert _PW._kc_args_to_input("{not json") == {"_raw": "{not json"}
    assert _PW._kc_args_to_input(7) == {"_raw": 7}
    assert _PW._kc_parse_tool_call({"type": "custom"}) == ("", None, "")
    args = '{"n": %s}' % _util.LONG_INT
    assert _PW._kc_args_to_input(args) == {"_raw": args}
    assert _PW._close_torn_prefix(args[:-1]) is None


# --------------------------------------------------------- turn accounting
def test_a_new_turn_id_closes_the_previous_turn(tmp):
    """A turn closes on a step with a new turnId, and at EOF: none is announced."""
    path = _write(tmp, [
        _kc_meta(),
        _loop(T0_MS, {"type": "step.begin", "turnId": "t1", "step": 1}),
        _loop(T0_MS + 1000, {"type": "step.begin", "turnId": "t1", "step": 2}),
        _usage_record(T0_MS + 2000, "k3", inputOther=10, output=5),
        _loop(T0_MS + 3000, {"type": "step.begin", "turnId": "t2", "step": 1}),
    ])
    _events, meta = _PW.extract_events(path)

    assert _types(meta) == ["metadata", "turn_begin", "step_begin",
                            "step_begin", "status_update", "turn_end",
                            "turn_begin", "step_begin", "turn_end"]
    report = _PW.compute_turns([], meta)
    assert "Total: 1 turns (2 incl. unbilled)" in report
    body = [ln.split() for ln in report.splitlines()[3:-2]]
    # Turn 1 saw the usage record; turn 2 saw none, so it is listed unnumbered.
    assert [(r[0], *r[-2:]) for r in body] == [("1", "10", "5"), ("unbilled", "0", "0")]


def test_the_last_turn_is_closed_at_end_of_file(tmp):
    path = _write(tmp, [_kc_meta(), _loop(T0_MS, {"type": "step.begin", "turnId": "t1", "step": 1})])
    _events, meta = _PW.extract_events(path)
    assert _types(meta) == ["metadata", "turn_begin", "step_begin", "turn_end"]
    assert meta[-1]["line"] == 2       # the line count, not a record's line


# ------------------------------------------------------- llm.error records
def test_llm_error_keeps_the_fields_the_status_plugin_reads(tmp):
    """The Kimi Discord status plugin classifies on these events' fields."""
    path = _write(tmp, [
        _kc_meta(),
        {"type": "llm.error", "time": T0_MS, "kind": "rate_limit",
         "retryable": True, "statusCode": 429, "errorName": "RateLimitError",
         "model": "kimi-k3", "message": "slow down"},
        {"type": "llm.error", "time": T0_MS + 1000},
    ])
    events, _meta = _PW.extract_events(path)

    assert _types(events) == ["api_error", "api_error"]
    assert events[0]["kind"] == "rate_limit"
    assert events[0]["retryable"] is True
    assert events[0]["status_code"] == 429
    assert events[0]["error_name"] == "RateLimitError"
    assert events[0]["model"] == "kimi-k3"
    assert events[0]["detail"] == "slow down"
    # A bare error still classifies: "other", not a crash and not a blank.
    assert events[1]["kind"] == "other"
    assert events[1]["retryable"] is False
    assert events[1]["detail"] == ""
    assert "API errors: 2" in _PW.compute_stats(events, [])


# ------------------------------------------------------- usage accounting
def test_usage_record_maps_camel_case_counters_onto_the_shared_shape(tmp):
    path = _write(tmp, [
        _kc_meta(),
        _usage_record(T0_MS, "k3", inputOther=11, output=22,
                      inputCacheRead=33, inputCacheCreation=44),
        _usage_record(T0_MS + 1000, "k3"),
    ])
    _events, meta = _PW.extract_events(path)
    updates = [m for m in meta if m["type"] == "status_update"]

    assert updates[0]["token_usage"] == {
        "input_other": 11, "output": 22,
        "input_cache_read": 33, "input_cache_creation": 44}
    assert updates[0]["model"] == "k3"
    # No usage counters means zeros, not missing keys.
    assert updates[1]["token_usage"] == {
        "input_other": 0, "output": 0,
        "input_cache_read": 0, "input_cache_creation": 0}


def test_wire_model_string_prices_the_record(tmp):
    path = _write(tmp, [
        _kc_meta(),
        _usage_record(T0_MS, "k3", inputOther=1_000_000,
                      inputCacheRead=2_000_000, inputCacheCreation=500_000,
                      output=100_000),
    ])
    _events, meta = _PW.extract_events(path)
    report = _PW.compute_cache(meta)

    # 1M fresh @ $3.00 + 2M cache_read @ $0.30 + 0.5M cache_create @ $3.00
    # + 0.1M output @ $15.00
    assert _category_cost(report, "Fresh input") == 3.00
    assert _category_cost(report, "Cache read") == 0.60
    assert _category_cost(report, "Cache create") == 1.50
    assert _category_cost(report, "Output") == 1.50
    assert _total(report) == 6.60
    assert "Detected model: kimi-k3" in report
    assert "input total:        3,500,000" in report


def test_a_mid_session_model_switch_reconciles_with_the_total(tmp):
    """Per-record rates, not one session-wide rate applied to summed tokens."""
    path = _write(tmp, [_kc_meta(), _usage_record(T0_MS, "kimi-for-coding", inputOther=1_000_000, output=1_000_000),
                        _usage_record(T0_MS + 24_000, "k3", inputOther=1_000_000, output=1_000_000)])
    _events, meta = _PW.extract_events(path)
    report = _PW.compute_cache(meta)

    # k2.7-code rates for the ambiguous id, k3 rates for the named one.
    assert _category_cost(report, "Fresh input") == 0.95 + 3.00
    assert _category_cost(report, "Output") == 4.00 + 15.00
    assert _total(report) == 22.95
    assert (_category_cost(report, "Fresh input")
            + _category_cost(report, "Output")) == _total(report)
    assert "PER TURN" in report and "(2 turns)" in report


def test_a_legacy_status_update_is_priced_by_its_own_time(tmp):
    """Legacy StatusUpdate carries no model, so its timestamp picks the model."""
    ts = "2026-08-01T00:00:00Z"          # past the k3 cutoff
    path = _write(tmp, [
        _legacy(ts, "StatusUpdate",
                {"token_usage": {"input_other": 1_000_000, "output": 0}}),
    ])
    events, meta = _PW.extract_events(path)
    report = _PW.compute_cache(meta, events=events)

    assert _total(report) == 3.00
    assert "Detected model: kimi-k3" in report


def test_explicit_rates_override_every_other_source(tmp):
    path = _write(tmp, [_kc_meta(), _usage_record(T0_MS, "k3", inputOther=1_000_000, output=1_000_000)])
    _events, meta = _PW.extract_events(path)
    rates = {"fresh": 1.0, "cache_read": 0.0, "cache_create": 0.0, "output": 2.0}
    report = _PW.compute_cache(meta, rates=rates)
    assert _total(report) == 3.00 and "Detected model: kimi-k3" in report
    assert "fresh=$1.00  cache_read=$0.00  cache_create=$0.00  output=$2.00" in report


def test_rates_naming_some_keys_replace_only_those_of_the_records_own_rates(tmp):
    path = _write(tmp, [_kc_meta(), _usage_record(T0_MS, "k3", inputOther=1_000_000, output=1_000_000)])
    report = _util.run_main(_PW, tmp, [path, "--cache", "--rates", "fresh=1"])[1]
    own = _PW.compute_cache(_PW.extract_events(path)[1])
    rest = own.split("  cache_read=", 1)[1].split("\n")[0]  # the model's own cache_read, cache_create and output rates
    assert f"fresh=$1.00  cache_read={rest}" in report
    assert _total(report) == _total(own) - _category_cost(own, "Fresh input") + 1.00


@pytest.mark.parametrize("spec, entry", [("fresh=1,outptu=9", "outptu=9"), ("fresh=abc", "fresh=abc"), ("fresh=1,output", "output")])
def test_a_bad_rates_entry_is_a_usage_error_naming_it(tmp, spec, entry):
    code, _out, err = _util.run_main(_PW, tmp, [_write(tmp, [_kc_meta()]), "--cache", "--rates", spec])
    assert code == 2 and f"bad entry {entry!r}" in err


def test_a_session_with_no_usage_records_says_so(tmp):
    assert "(no StatusUpdate with token_usage found)" in _PW.compute_cache([])
    assert "(no StatusUpdate with token_usage found)" in \
        _PW.compute_context_growth([])


def test_context_growth_deduplicates_repeated_lines_and_shows_deltas(tmp):
    meta = [
        {"type": "status_update", "line": 1, "ts": T0_MS / 1000.0,
         "token_usage": {"input_other": 100, "input_cache_read": 900,
                         "input_cache_creation": 0, "output": 10}},
        {"type": "status_update", "line": 1, "ts": T0_MS / 1000.0,
         "token_usage": {"input_other": 100, "input_cache_read": 900,
                         "input_cache_creation": 0, "output": 20}},
        {"type": "status_update", "line": 2, "ts": T0_MS / 1000.0 + 1,
         "token_usage": {"input_other": 200, "input_cache_read": 1_300,
                         "input_cache_creation": 0, "output": 30}},
    ]
    report = _PW.compute_context_growth(meta)
    assert "Total: 2 snapshots" in report
    assert "final context: 1,500 input tokens" in report
    assert "+500" in report          # 1,500 - 1,000, the second snapshot


# ---------------------------------------------------------- legacy format
def test_legacy_records_extract_into_the_same_event_shapes(tmp):
    ts = "2026-06-01T10:00:00Z"
    path = _write(tmp, [
        _legacy(ts, "TurnBegin", {"user_input": [{"text": "hi"}]}),
        _legacy(ts, "ContentPart", {"type": "think", "think": "hmm"}),
        _legacy(ts, "ContentPart", {"type": "text", "text": "sure"}),
        _legacy(ts, "ToolCall",
                {"id": "c1", "function": {"name": "Shell",
                                          "arguments": '{"command": "ls"}'}}),
        _legacy(ts, "ToolResult",
                {"tool_call_id": "c1",
                 "return_value": {"output": "a.txt", "is_error": False}}),
        _legacy(ts, "SubagentEvent",
                {"parent_tool_call_id": "c1", "agent_id": "a1",
                 "subagent_type": "explore", "event": {"type": "start"}}),
        _legacy(ts, "TurnEnd", {}),
    ])
    events, meta = _PW.extract_events(path)

    assert _types(events) == ["user_message", "thinking", "assistant_text",
                              "tool_call", "tool_result", "subagent_event"]
    assert events[0]["detail"] == "hi"
    assert events[3]["tool_input"] == {"command": "ls"}
    assert events[4]["detail"] == "a.txt"
    assert _types(meta) == ["turn_begin", "turn_end"]
    assert "explore" in _PW.compute_subagents(events, meta)


@pytest.mark.parametrize("args", ["{truncated", '{"n": %s}' % _util.LONG_INT], ids=["truncated", "long-integer"])
def test_legacy_tool_arguments_that_are_not_json_are_preserved(tmp, args):
    path = _write(tmp, [
        _legacy("2026-06-01T10:00:00Z", "ToolCall",
                {"id": "c1", "function": {"name": "Shell",
                                          "arguments": args}}),
    ])
    events, _meta = _PW.extract_events(path)
    assert events[0]["tool_input"] == {"_raw": args}


# ------------------------------------------- damaged and compressed files
def test_a_torn_record_is_salvaged_rather_than_dropped(tmp):
    """Two objects on one line, the first truncated, are salvaged and marked."""
    good = json.dumps({"type": "usage.record", "time": T0_MS,
                       "model": "k3", "usage": {"output": 5}})
    torn = '{"type": "llm.error", "time": %d, "kind": "timeo' % T0_MS
    objs = list(_PW._iter_json_objects(torn + good))

    assert len(objs) == 2
    assert objs[0]["_torn_truncated"] is True
    assert objs[0]["kind"] == "timeo"
    assert objs[1]["model"] == "k3"


@pytest.mark.parametrize("bad, errors", [("not json at all", 1), ('{"type": "x", "time": %s}' % _util.LONG_INT, 1), ('7\n[]\n"text"\nnull', 4)])
def test_an_unsalvageable_line_becomes_a_parse_error_event(tmp, bad, errors):
    for meta, good in ((_kc_meta(), {"type": "turn.prompt"}), ({"type": "metadata"}, _legacy(1.0, "TurnBegin", {}))):
        events, _meta = _PW.extract_events(_write(tmp, [bad, meta, good]))  # bad first: format detection reads it too
        assert _types(events) == ["parse_error"] * errors + ["user_message"]
        assert not errors or "line 1" in events[0]["detail"]


@pytest.mark.parametrize("line", ["not json at all", json.dumps({"message": {"type": "TurnEnd", "payload": {}}})],
                         ids=["unparseable-line", "record-without-timestamp"])
def test_a_directory_reports_what_its_wire_file_reports(tmp, line):
    os.makedirs(f"{tmp}/d/a")
    legacy = [{"type": "metadata", "protocol_version": "1.10"}, _legacy(1782000000.0, "TurnBegin", {"user_input": "hi"}), line,
              _legacy(1782000002.0, "TurnEnd", {})]
    path = _util.write_jsonl(f"{tmp}/d/a/wire.jsonl", legacy)
    assert _util.run_main(_PW, tmp, [f"{tmp}/d", "--stats"]) == _util.run_main(_PW, tmp, [path, "--stats"])


def _decoded(loads, line):
    try:
        return loads(line)
    except json.JSONDecodeError:
        return "JSONDecodeError"


def test_a_line_decodes_exactly_as_json_loads_decodes_it():
    lines = ['{"a": [1, {"b": null}]}', ' {"a": 1}', '{"a": 1}\r', '{"a": 1}{"b": 2}', '\ufeff{"a": 1}', "7", '{"a": "x', "", "x"]
    assert [_decoded(_PW._loads_line, ln) for ln in lines] == [_decoded(json.loads, ln) for ln in lines]


def test_an_xz_archived_wire_file_reads_like_a_plain_one(tmp):
    """The R2 archive stores wire.jsonl.xz; the parser reads either form."""
    path = os.path.join(tmp, "wire.jsonl.xz")
    with lzma.open(path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(_kc_meta()) + "\n")
        fh.write(json.dumps({"type": "turn.prompt", "time": T0_MS,
                             "input": [{"type": "text", "text": "hi"}]}) + "\n")
    events, _meta = _PW.extract_events(path)
    assert _types(events) == ["user_message"]
    assert events[0]["detail"] == "hi"


# ---------------------------------------------------- pairing and reports
def test_calls_pair_with_results_and_unpaired_calls_are_orphans(tmp):
    path = _write(tmp, [
        _kc_meta(),
        _loop(T0_MS, {"type": "tool.call", "name": "Shell",
                      "toolCallId": "c1", "args": {"command": "ls"}}),
        _loop(T0_MS + 500, {"type": "tool.call", "name": "ReadFile",
                            "toolCallId": "c2", "args": {"path": "/tmp/x"}}),
        _loop(T0_MS + 9000, {"type": "tool.call", "name": "Shell",
                             "toolCallId": "c3", "args": {"command": "id"}}),
        _loop(T0_MS + 10_000, {"type": "tool.result", "toolCallId": "c1",
                               "result": {"output": "a.txt"}}),
    ])
    events, _meta = _PW.extract_events(path)
    _PW.annotate_parallel(events)
    _PW.link_pairs(events)

    calls = [e for e in events if e["type"] == "tool_call"]
    assert calls[0]["paired_result"]["detail"] == "a.txt"
    # c1 and c2 are 0.5s apart, one dispatch; c3 is 9s later.
    assert [c.get("batch_size", 1) for c in calls] == [2, 2, 1]

    orphans = _PW.compute_tool_orphans(events)
    assert "2 orphaned calls" in orphans
    assert "ReadFile" in orphans and "id" in orphans


def test_stats_counts_each_event_class(tmp):
    path = _write(tmp, [
        _kc_meta(),
        {"type": "turn.prompt", "time": T0_MS, "input": [{"type": "text", "text": "hi"}]},
        _loop(T0_MS + 1000, {"type": "step.begin", "turnId": "t1", "step": 1}),
        _loop(T0_MS + 2000, {"type": "content.part", "turnId": "t1", "part": {"type": "text", "text": "sure"}}),
        _loop(T0_MS + 3000, {"type": "tool.call", "name": "Shell", "toolCallId": "c1", "args": {"command": "ls"}}),
        _loop(T0_MS + 4000, {"type": "tool.result", "toolCallId": "c1", "result": {"isError": True, "output": "boom"}}),
    ])
    report = _PW.compute_stats(*_PW.extract_events(path))
    for expected in ("User msgs:  1", "Asst msgs:  1", "Tool calls: 1", "Results:    1 (1 errors)", "Turns:      0", "Steps:      1", "Shell                   1"):
        assert expected in report


def test_timestamps_parse_from_every_form_the_formats_use(tmp):
    epoch = _PW.parse_timestamp(1_784_300_000)
    iso_z = _PW.parse_timestamp("2026-07-16T14:45:55Z")
    assert epoch is not None and epoch.tzinfo is not None
    assert iso_z is not None and iso_z.hour == 14
    assert _PW.parse_timestamp("1784300000") == epoch
    for bad in ("", "not a time", 1e18, 1e20, -1e20, float("inf"), float("-inf"), float("nan"), "1e18", "1e20", "inf", "nan"):
        assert _PW.parse_timestamp(bad) is None
    assert _PW.short_time("") == "????-??-?? ??:??:??" and _PW.short_time(1e20) == "????-??-?? ??:??:??"
    path = _write(tmp, [
        {"type": "metadata", "protocol_version": "1.10"},
        {"timestamp": 1e20, "message": {"type": "TurnBegin", "payload": {"user_input": "hi"}}},
        {"timestamp": 1782000002.0, "message": {"type": "TurnEnd", "payload": {}}},
    ])
    report = _PW.compute_stats(*_PW.extract_events(path))
    assert "User msgs:  1" in report
    huge = _write(tmp, [_kc_meta(10 ** 400), _loop(10 ** 400, {"type": "step.begin", "turnId": "0", "step": 1})])
    assert "Steps:      1" in _PW.compute_stats(*_PW.extract_events(huge))
