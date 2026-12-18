"""Suite for parse_codex.py — the Codex rollout parser.

Each trap that yields a plausible but wrong token sum gets a regression test
with hand-computed values, on synthetic records in the real schema.
"""
import json
import os
import re
import tempfile

import pytest

import _util

_PC = _util.load(os.path.join(_util.SCRIPTS, "parse_codex.py"))


def _usage(inp, cached, out, write=0, reasoning=0):
    return {
        "input_tokens": inp,
        "cached_input_tokens": cached,
        "cache_write_input_tokens": write,
        "output_tokens": out,
        "reasoning_output_tokens": reasoning,
        "total_tokens": inp + out,
    }


def _token_line(ts, total, last):
    return {"timestamp": ts, "type": "event_msg",
            "payload": {"type": "token_count",
                        "info": {"total_token_usage": total,
                                 "last_token_usage": last,
                                 "model_context_window": 258400},
                        "rate_limits": {"plan_type": "pro",
                                        "primary": {"used_percent": 4.0,
                                                    "window_minutes": 10080}}}}


def _model_line(ts, model):
    return {"timestamp": ts, "type": "turn_context",
            "payload": {"turn_id": "t1", "model": model, "effort": "xhigh"}}


def _meta_line(ts, session_id, forked_from=None):
    payload = {"session_id": session_id, "cwd": "/root", "cli_version": "0.146.0"}
    if forked_from:
        payload["forked_from_id"] = forked_from
    return {"timestamp": ts, "type": "session_meta", "payload": payload}


def _write(tmpdir, name, records):
    path = os.path.join(tmpdir, name)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return path


def _events(path):
    evs = _PC.extract_events([path])
    _PC.backfill_models(evs)
    _PC.link_pairs(evs)
    return evs


# ---------------------------------------------------------------- pricing
# Each block's cost is claudit's: its dated per-model rate, long-context meter, --rates override.
_SNIPPET = [("2026-12-01T10:00:05Z", "gpt-6.1-sol", 100_000, 90_000, 0, 1_000),
            ("2026-12-01T10:01:05Z", "gpt-6-astra", 100_000, 90_000, 0, 1_000),
            ("2026-12-01T10:02:05Z", "gpt-5.6-sol", 100_000, 90_000, 0, 2_000)]
_LATE = ("2026-12-05T10:02:05Z", "gpt-5.6-sol", 100_000, 90_000, 0, 2_000)
_COST_ROWS = [  # (requests, extra argv, expected costs, lines shown, estimate notes)
    (_SNIPPET, [], {"gpt-6.1-sol": 0.039, "gpt-6-astra": 0.24, "gpt-5.6-sol": 0.116, "TOTAL": 0.395}, [], 0),
    (_SNIPPET[:2] + [_LATE], [], {"gpt-5.6-sol": 0.155, "TOTAL": 0.434}, [], 0),
    ([_SNIPPET[2], _LATE], [], {"gpt-5.6-sol": 0.271},
     ["in=4.00 cached=0.40 write=5.00 out=20.00", "in=5.00 cached=0.50 write=6.25 out=30.00"], 0),
    ([("2026-10-01T00:00:00Z", "gpt-6.1-terra", 100_000, 90_000, 0, 1_000), ("2026-12-01T00:00:00Z", "gpt-9-zeta", 100_000, 90_000, 0, 1_000)],
     [], {"gpt-6.1-terra": 0.12, "gpt-9-zeta": 0.12}, ["in=5.00 cached=0.50 write=10.00 out=25.00"], 2),
    ([("2026-12-01T00:00:00Z", "gpt-6.1-sol", 100_000, 60_000, 20_000, 0)], [], {"gpt-6.1-sol": 0.096}, [], 0),
    ([("2026-12-01T00:00:00Z", "gpt-6.1-sol", 272_000, 0, 0, 0), ("2026-12-01T00:01:00Z", "GPT6.1-Sol", 300_000, 0, 0, 1_000),
      ("2026-12-01T00:02:00Z", "gpt-9-zeta", 300_000, 0, 0, 1_000)], [], {"gpt-6.1-sol": 0.544, "GPT6.1-Sol": 1.215, "gpt-9-zeta": 3.0375}, [], 1),
    (_SNIPPET[:1], ["--rates", "output=100"], {"gpt-6.1-sol": 0.129}, ["in=2.00 cached=0.10 write=2.50 out=100.00  [--rates override]"], 0),
]


@pytest.mark.parametrize("requests,argv,costs,shown,notes", _COST_ROWS)
def test_cache_prices_each_request_at_its_dated_rate(tmp, requests, argv, costs, shown, notes):
    records, total = [], _usage(0, 0, 0)
    for ts, model, inp, cached, write, out in requests:
        last = _usage(inp, cached, out, write=write)
        total = {k: v + last[k] for k, v in total.items()}
        records += [_model_line(ts, model), _token_line(ts, total, last)]
    path = _write(tmp, "rollout-cost.jsonl", records)
    lines = []
    _PC.mode_cache(_events(path), _PC.build_parser().parse_args([path, "--cache", *argv]), lines.append)
    text = "\n".join(lines)
    got = dict(re.findall(r"MODEL (\S+) .*?\n  COST: +\$([\d.]+)", text, re.S))
    got["TOTAL"] = re.search(r"TOTAL COST .*: \$([\d.]+)", text).group(1)
    assert {k: got[k] for k in costs} == {k: "%.4f" % v for k, v in costs.items()}, text
    assert all(line in text for line in shown) and text.count("is an estimate") == notes, text


def test_rates_override_parses_and_rejects_junk():
    got = _PC.parse_rates("input=1,cached=0.1,output=5")
    assert got == {"input": 1.0, "cached": 0.1, "output": 5.0}, got
    for bad in ("nonsense", "banana=3", "", "input=-1", "input=nan",
                "output=inf"):
        try:
            _PC.parse_rates(bad)
        except ValueError:
            continue
        raise AssertionError("parse_rates accepted %r" % bad)


def test_verbose_is_a_real_alias_for_full():
    args = _PC.build_parser().parse_args(["rollout.jsonl", "--verbose"])
    assert args.full is True


# ------------------------------------------------- cumulative counter math
def test_duplicate_token_counts_are_not_double_counted():
    """A repeated token_count must contribute nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        first = _usage(1000, 0, 10)
        second = _usage(3000, 500, 30)
        path = _write(tmp, "rollout-dupe.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "sess-a"),
            _model_line("2026-08-05T10:00:01.000Z", "gpt-5.6-sol"),
            _token_line("2026-08-05T10:00:02.000Z", first, first),
            _token_line("2026-08-05T10:00:03.000Z", first, first),   # duplicate
            _token_line("2026-08-05T10:00:04.000Z", first, first),   # duplicate
            _token_line("2026-08-05T10:00:05.000Z", second,
                        _usage(2000, 500, 20)),
        ])
        reqs = _PC.request_usage(_events(path))
    assert len(reqs) == 2, [r["usage"] for r in reqs]
    assert sum(r["usage"]["input_tokens"] for r in reqs) == 3000
    assert sum(r["usage"]["output_tokens"] for r in reqs) == 30


def test_forked_baseline_is_excluded_from_this_sessions_cost():
    """A fork inherits the parent's cumulative total; it is not our spend."""
    with tempfile.TemporaryDirectory() as tmp:
        # Opens at 5,000,000 input tokens from a parent; its first request added 2,000.
        first_total = _usage(5_002_000, 4_000_000, 700)
        first_last = _usage(2_000, 1_500, 100)
        second_total = _usage(5_005_000, 4_002_000, 750)
        second_last = _usage(3_000, 2_000, 50)
        path = _write(tmp, "rollout-fork.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "sess-b", forked_from="sess-a"),
            _model_line("2026-08-05T10:00:01.000Z", "gpt-5.6-sol"),
            _token_line("2026-08-05T10:00:02.000Z", first_total, first_last),
            _token_line("2026-08-05T10:00:03.000Z", second_total, second_last),
            # A repeat of the same reading, so a naive last_token_usage sum fails.
            _token_line("2026-08-05T10:00:04.000Z", second_total, second_last),
        ])
        evs = _events(path)
        reqs = _PC.request_usage(evs)
    own_input = sum(r["usage"]["input_tokens"] for r in reqs)
    # 2,000 for the first request + 3,000 for the second. NOT 5,005,000 (the
    # cumulative counter) and NOT 8,000 (last_token_usage summed with the dupe).
    assert own_input == 5_000, own_input
    own_output = sum(r["usage"]["output_tokens"] for r in reqs)
    assert own_output == 150, own_output
    # And the inherited baseline really is in the file, unspent by us.
    assert reqs[-1]["cumulative"]["input_tokens"] == 5_005_000


# -------------------------------------------------------- model attribution
def test_model_comes_from_the_preceding_turn_context():
    """token_count carries no model; the most recent turn_context supplies it."""
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, "rollout-mixed.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "sess-d"),
            _model_line("2026-08-05T10:00:01.000Z", "gpt-5.6-sol"),
            _token_line("2026-08-05T10:00:02.000Z", _usage(1000, 0, 10),
                        _usage(1000, 0, 10)),
            _model_line("2026-08-05T10:00:03.000Z", "gpt-5.6-terra"),
            _token_line("2026-08-05T10:00:04.000Z", _usage(3000, 0, 30),
                        _usage(2000, 0, 20)),
        ])
        reqs = _PC.request_usage(_events(path))
    assert [r["model"] for r in reqs] == ["gpt-5.6-sol", "gpt-5.6-terra"], \
        [r["model"] for r in reqs]


def test_backfill_only_when_the_file_declares_one_model():
    """A fork's replayed prefix takes the file's one model; with two, none."""
    with tempfile.TemporaryDirectory() as tmp:
        single = _write(tmp, "rollout-single.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "sess-e", forked_from="sess-a"),
            _token_line("2026-08-05T10:00:01.000Z", _usage(1000, 0, 10),
                        _usage(1000, 0, 10)),
            _model_line("2026-08-05T10:00:02.000Z", "gpt-5.6-sol"),
        ])
        mixed = _write(tmp, "rollout-two.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "sess-f", forked_from="sess-a"),
            _token_line("2026-08-05T10:00:01.000Z", _usage(1000, 0, 10),
                        _usage(1000, 0, 10)),
            _model_line("2026-08-05T10:00:02.000Z", "gpt-5.6-sol"),
            _model_line("2026-08-05T10:00:03.000Z", "gpt-5.6-terra"),
        ])
        single_reqs = _PC.request_usage(_events(single))
        mixed_reqs = _PC.request_usage(_events(mixed))
    assert single_reqs[0]["model"] == "gpt-5.6-sol", single_reqs[0]["model"]
    assert mixed_reqs[0]["model"] is None, mixed_reqs[0]["model"]


# ------------------------------------------------------------- extraction
def test_exec_command_string_survives_js_quoting():
    """The command lives inside a JS literal with mixed quoting and escapes."""
    src = ('const r = await tools.exec_command({cmd:"grep -n \\"x\\" a.py '
           '&& echo \\\'done\\\'","workdir":"/root","yield_time_ms":10000}); '
           'text(r.output)')
    assert _PC.js_string_value(src, "cmd") == \
        'grep -n "x" a.py && echo \'done\'', _PC.js_string_value(src, "cmd")
    assert _PC.js_string_value(src, "workdir") == "/root"
    assert _PC.js_string_value(src, "missing") is None


def test_js_string_preserves_windows_paths_and_unknown_escapes():
    src = r'tools.exec_command({cmd:"rg \\d+ C:\\Users\\me\\src", workdir:"C:\\work"})'
    assert _PC.js_string_value(src, "cmd") == r"rg \d+ C:\Users\me\src"
    assert _PC.js_string_value(src, "workdir") == r"C:\work"
    assert _PC.js_string_value(r'{cmd:"\u0041\x42\q"}', "cmd") == "AB\\q"


def test_exec_apis_lists_every_tool_in_first_seen_order():
    src = "tools.apply_patch({}); tools.exec_command({}); tools.apply_patch({})"
    assert _PC.exec_apis(src) == ["apply_patch", "exec_command"]


def test_failed_script_output_is_classified_as_an_error():
    ok = _PC.classify("response_item",
                      {"type": "custom_tool_call_output", "call_id": "c1",
                       "output": [{"type": "input_text", "text": "Script completed\nfine"}]})
    bad = _PC.classify("response_item",
                       {"type": "custom_tool_call_output", "call_id": "c2",
                        "output": [{"type": "input_text", "text": "Script failed\nboom"}]})
    bg = _PC.classify("response_item",
                      {"type": "custom_tool_call_output", "call_id": "c3",
                       "output": [{"type": "input_text",
                                   "text": "Script running with cell ID 15"}]})
    assert ok[1]["ok"] is True and bad[1]["ok"] is False
    assert bg[1]["bg"] is True


def test_tool_calls_pair_with_their_outputs_by_call_id():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, "rollout-pairs.jsonl", [
            {"timestamp": "2026-08-05T10:00:00.000Z", "type": "response_item",
             "payload": {"type": "custom_tool_call", "name": "exec",
                         "call_id": "call_1",
                         "input": 'tools.exec_command({cmd:"ls"})'}},
            {"timestamp": "2026-08-05T10:00:01.000Z", "type": "response_item",
             "payload": {"type": "custom_tool_call_output", "call_id": "call_1",
                         "output": [{"type": "input_text",
                                     "text": "Script completed"}]}},
            {"timestamp": "2026-08-05T10:00:02.000Z", "type": "response_item",
             "payload": {"type": "custom_tool_call", "name": "exec",
                         "call_id": "call_2",
                         "input": 'tools.exec_command({cmd:"pwd"})'}},
        ])
        evs = _events(path)
    calls = [e for e in evs if e["kind"] == "tool_call"]
    assert len(calls) == 2, len(calls)
    assert calls[0].get("result") is not None
    assert calls[1].get("result") is None  # orphan: --tool-orphans finds this
    assert calls[0]["cmd"] == "ls"


def test_same_basename_files_do_not_merge_usage_or_tool_pairs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for index, model in enumerate(("gpt-5.6-sol", "gpt-5.6-terra")):
            directory = os.path.join(tmp, str(index))
            os.makedirs(directory)
            path = _write(directory, "rollout-same.jsonl", [
                _meta_line("2026-08-05T1%d:00:00.000Z" % index, "s%d" % index),
                _model_line("2026-08-05T1%d:00:01.000Z" % index, model),
                _token_line("2026-08-05T1%d:00:02.000Z" % index,
                            _usage(1000 + index, 0, 10),
                            _usage(1000 + index, 0, 10)),
                {"timestamp": "2026-08-05T1%d:00:03.000Z" % index,
                 "type": "response_item",
                 "payload": {"type": "custom_tool_call", "name": "exec",
                             "call_id": "reused",
                             "input": 'tools.exec_command({cmd:"cmd%d"})' % index}},
                {"timestamp": "2026-08-05T1%d:00:04.000Z" % index,
                 "type": "response_item",
                 "payload": {"type": "custom_tool_call_output",
                             "call_id": "reused", "output": "result%d" % index}},
            ])
            paths.append(path)
        evs = _PC.extract_events(paths)
        _PC.backfill_models(evs)
        _PC.link_pairs(evs)
        reqs = _PC.request_usage(evs)
    assert {r["model"] for r in reqs} == {"gpt-5.6-sol", "gpt-5.6-terra"}
    calls = [e for e in evs if e["kind"] == "tool_call"]
    assert [c["result"]["text"] for c in calls] == ["result0", "result1"]


def test_stats_tool_usage_counts_one_entry_per_call():
    payloads = [{"type": "custom_tool_call", "name": "exec",
                 "input": "tools.exec_command({}); tools.whoami({})"},
                {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "function_call", "name": "shell", "arguments": "{}"}]
    kinds = [_PC.classify("response_item", p) for p in payloads]
    lines = []
    _PC.mode_stats([{"kind": k, "ts": None, "src": "f", **d} for k, d in kinds],
                   None, lines.append)
    text = "\n".join(lines)
    assert "Tool calls: 3" in text, text
    assert text.split("TOOL USAGE:")[1].split() == [
        "exec_command", "1", "apply_patch", "1", "shell", "1"], text


def test_session_id_glob_characters_are_literal():
    with tempfile.TemporaryDirectory() as tmp:
        literal = _write(tmp, "rollout-id[1].jsonl", [_meta_line(
            "2026-08-05T10:00:00.000Z", "literal")])
        _write(tmp, "rollout-id1.jsonl", [_meta_line(
            "2026-08-05T10:00:00.000Z", "wildcard")])
        old_root = _PC.DEFAULT_ROOT
        _PC.DEFAULT_ROOT = tmp
        try:
            assert _PC.resolve_target("id[1]") == [literal]
        finally:
            _PC.DEFAULT_ROOT = old_root


def test_malformed_lines_are_skipped_not_fatal():
    """Rollouts are appended to live; a torn final line must not crash a read."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rollout-torn.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(_meta_line("2026-08-05T10:00:00.000Z", "s")) + "\n")
            fh.write("\n")
            fh.write("{not json at all\n")
            fh.write('{"timestamp": "2026-08-05T10:00:01.000Z", "type": "event_msg",'
                     ' "payload": {"type": "user_message", "message": "hi"}}\n')
            fh.write('{"timestamp": "2026-08-05T10:00:02.0')  # torn write
        evs = _events(path)
    kinds = [e["kind"] for e in evs]
    assert "meta" in kinds and "user" in kinds, kinds


def test_timestamps_normalize_to_utc():
    got = _PC.parse_ts("2026-08-05T10:00:00.000Z")
    assert got is not None and got.tzinfo is not None
    assert got.hour == 10 and got.utcoffset().total_seconds() == 0
    assert _PC.parse_ts(None) is None
    assert _PC.parse_ts("not a time") is None


def test_forks_mode_reports_shared_ids_and_inherited_baselines():
    with tempfile.TemporaryDirectory() as tmp:
        base = _usage(4_000_000, 3_000_000, 500)
        _write(tmp, "rollout-parent.jsonl", [
            _meta_line("2026-08-05T10:00:00.000Z", "shared-id"),
            _model_line("2026-08-05T10:00:01.000Z", "gpt-5.6-sol"),
            _token_line("2026-08-05T10:00:02.000Z", _usage(1000, 0, 10),
                        _usage(1000, 0, 10)),
        ])
        _write(tmp, "rollout-child.jsonl", [
            # A fork keeps the PARENT's session_id.
            _meta_line("2026-08-05T11:00:00.000Z", "shared-id",
                       forked_from="shared-id"),
            _model_line("2026-08-05T11:00:01.000Z", "gpt-5.6-sol"),
            _token_line("2026-08-05T11:00:02.000Z", base, _usage(500, 200, 5)),
        ])
        evs = _PC.extract_events(_PC.resolve_target(tmp))
        _PC.backfill_models(evs)
        lines = []
        _PC.mode_forks(evs, None, lines.append)
    text = "\n".join(lines)
    assert "shared-id" in text
    assert "in 2 files" in text, text
    assert "inherited from parent" in text, text
    # total_tokens 4,000,500 at the first snapshot, less its own 505.
    assert "3,999,995" in text, text
