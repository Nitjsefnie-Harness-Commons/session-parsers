"""Suite for parse_codex.py — the Codex rollout parser.

Each trap that yields a plausible but wrong token sum gets a regression test
with hand-computed values, on synthetic records in the real schema.
"""
import json
import os
import re
from datetime import datetime, timedelta, timezone

import pytest

import _util

_PC = _util.load(os.path.join(_util.SCRIPTS, "parse_codex.py"))


def _usage(inp, cached, out, write=0, reasoning=0):
    return {"input_tokens": inp, "cached_input_tokens": cached, "cache_write_input_tokens": write,
            "output_tokens": out, "reasoning_output_tokens": reasoning, "total_tokens": inp + out}


def _token_line(ts, total, last):
    return {"timestamp": ts, "type": "event_msg",
            "payload": {"type": "token_count",
                        "info": {"total_token_usage": total, "last_token_usage": last, "model_context_window": 258400},
                        "rate_limits": {"plan_type": "pro", "primary": {"used_percent": 4.0, "window_minutes": 10080}}}}


def _model_line(ts, model):
    return {"timestamp": ts, "type": "turn_context", "payload": {"turn_id": "t1", "model": model, "effort": "xhigh"}}


def _meta_line(ts, session_id, forked_from=None):
    payload = {"session_id": session_id, "cwd": "/root", "cli_version": "0.146.0"}
    if forked_from:
        payload["forked_from_id"] = forked_from
    return {"timestamp": ts, "type": "session_meta", "payload": payload}


def _ts(sec):
    return (datetime(2026, 9, 1, 10, tzinfo=timezone.utc) + timedelta(seconds=sec)).isoformat()


def _at(sec, ptype, rtype="event_msg", **payload):
    return {"timestamp": _ts(sec), "type": rtype, "payload": {"type": ptype, **payload}}


def _tok(sec, total, last=(1000, 0, 100)):
    return _token_line(_ts(sec), _usage(*total), _usage(*last))


def _write(tmpdir, name, records):
    return _util.write_jsonl(os.path.join(tmpdir, name), records)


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
_ONE = (100_000, 90_000, 0, 1_000)
_FORK = [("2026-09-01T10:00:00Z", None, *_ONE)] * 2 + [("2026-09-01T10:00:05Z", "gpt-5.6-luna", *_ONE), ("2026-09-01T10:01:05Z", "gpt-5.6-terra", *_ONE)]
_SEARCH = {"timestamp": "2026-12-01T10:00:03Z", "type": "response_item", "payload": {"type": "web_search_call", "action": {"query": "q"}}}
_SEARCH_END = {"timestamp": "2026-12-01T10:00:03Z", "type": "event_msg", "payload": {"type": "web_search_end", "query": "q"}}
_LUNA, _IDLE = ("2026-12-01T10:00:05Z", "gpt-5.6-luna", *_ONE), ("2026-12-01T10:00:09Z", "gpt-5.6-luna", 0, 0, 0, 0)
_RECORD = {"timestamp": "2026-09-01T09:59:59.5Z", "type": "token_usage_record", "payload": {"response_id": "r", "usage": _usage(100_000, 90_000, 1_000)}}
_COMPACTION = [_RECORD, {"timestamp": "2026-09-01T09:59:59.5Z", "type": "compacted", "payload": {}}]
_SETTINGS = {tier: {"timestamp": "2026-12-01T10:00:00Z", "type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {"service_tier": tier}}}
             for tier in (None, "default", "priority", "flex")}
_COST_ROWS = [  # (requests, extra argv, expected costs, lines shown, estimate notes)
    (_SNIPPET, [], {"gpt-6.1-sol": 0.039, "gpt-6-astra": 0.24, "gpt-5.6-sol": 0.116, "TOTAL": 0.395}, [], 0),
    (_SNIPPET[:2] + [_LATE], [], {"gpt-5.6-sol": 0.155, "TOTAL": 0.434}, [], 0),
    ([_SNIPPET[2], _LATE], [], {"gpt-5.6-sol": 0.271}, ["in=4.00 cached=0.40 write=5.00 out=20.00", "in=5.00 cached=0.50 write=6.25 out=30.00"], 0),
    ([("2026-10-01T00:00:00Z", "gpt-6.1-terra", 100_000, 90_000, 0, 1_000), ("2026-12-01T00:00:00Z", "gpt-9-zeta", 100_000, 90_000, 0, 1_000)],
     [], {"gpt-6.1-terra": 0.12, "gpt-9-zeta": 0.12}, ["in=5.00 cached=0.50 write=10.00 out=25.00"], 2),
    ([("2026-12-01T00:00:00Z", "gpt-6.1-sol", 100_000, 60_000, 20_000, 0)], [], {"gpt-6.1-sol": 0.096}, [], 0),
    ([("2026-12-01T00:00:00Z", "gpt-6.1-sol", 272_000, 0, 0, 0), ("2026-12-01T00:01:00Z", "GPT6.1-Sol", 300_000, 0, 0, 1_000),
      ("2026-12-01T00:02:00Z", "gpt-9-zeta", 300_000, 0, 0, 1_000)], [], {"gpt-6.1-sol": 0.544, "GPT6.1-Sol": 1.215, "gpt-9-zeta": 3.0375}, [], 1),
    (_SNIPPET[:1], ["--rates", "output=100"], {"gpt-6.1-sol": 0.129}, ["in=2.00 cached=0.10 write=2.50 out=100.00  [--rates override]"], 0),
    ([("2026-12-01T10:00:05Z", "gpt-9-zeta", *_ONE)], ["--rates", "input=1,cached=0.125,cache_write=0.00001,output=1.25"],
     {"gpt-9-zeta": 0.0225}, ["in=1.00 cached=0.125 write=0.00001 out=1.25  [--rates override]"], 0),
    # A fork's leading requests take the file's first declared model, by line, not timestamp.
    (_FORK, [], {"gpt-5.6-luna": 0.015, "gpt-5.6-terra": 0.05, "TOTAL": 0.065}, [], 0),
    ([_FORK[0], _FORK[3], ("2026-09-01T09:00:00Z", "gpt-5.6-luna", *_ONE)], [], {"gpt-5.6-terra": 0.1, "gpt-5.6-luna": 0.005}, [], 0),
    # A web_search_call bills on the file's next snapshot, a non-advancing one on the request before.
    ([_SEARCH, _LUNA], [], {"gpt-5.6-luna": 0.015, "TOTAL": 0.015}, ["TOTAL   requests=1 "], 0),
    ([_LUNA, _IDLE, _SEARCH, _IDLE, _SEARCH], [], {"gpt-5.6-luna": 0.015}, ["TOTAL   requests=1 "], 0),
    ([_SEARCH_END, _LUNA], [], {"gpt-5.6-luna": 0.005}, [], 0),
    # A usage record bills only right before `compacted`, at the model and tier of its own line.
    ([_SETTINGS["priority"], _LUNA, *_COMPACTION, _SETTINGS[None], _RECORD, _LUNA], [], {"gpt-5.6-luna": 0.025}, ["TOTAL   requests=3  input=300,000 "], 0),
    # The tier of the last settings record multiplies the token rates, not the search fee; one without a factor is noted.
    ([_SETTINGS["default"], _LUNA, _SETTINGS["priority"], _SEARCH, _LUNA, _SETTINGS[None], _LUNA], [], {"gpt-5.6-luna": 0.03}, [], 0),
    ([_SETTINGS["flex"], _LUNA, _SETTINGS["priority"], ("2026-12-01T00:00:00Z", "gpt-9-zeta", *_ONE)], [], {"gpt-5.6-luna": 0.005, "gpt-9-zeta": 0.12},
     ["NOTE: no factor for service tier flex priced 1 request(s): billed at the standard rate", "NOTE: no rate row priced 1 request(s): billed at the claude-opus-4-7 default"], 2),
]


@pytest.mark.parametrize("requests,argv,costs,shown,notes", _COST_ROWS)
def test_cache_prices_each_request_at_its_dated_rate(tmp, requests, argv, costs, shown, notes):
    records, total = [], _usage(0, 0, 0)
    for request in requests:
        if isinstance(request, dict):
            records.append(request)
            continue
        ts, model, inp, cached, write, out = request
        last = _usage(inp, cached, out, write=write)
        total = {k: v + last[k] for k, v in total.items()}
        records += ([_model_line(ts, model)] if model else []) + [_token_line(ts, total, last)]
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
    for bad in ("nonsense", "banana=3", "", "input=-1", "input=nan", "output=inf"):
        with pytest.raises(ValueError):
            _PC.parse_rates(bad)


def test_verbose_is_a_real_alias_for_full():
    args = _PC.build_parser().parse_args(["rollout.jsonl", "--verbose"])
    assert args.full is True


# ------------------------------------------------- cumulative counter math
def test_forked_baseline_is_excluded_from_this_sessions_cost(tmp):
    """A fork inherits the parent's cumulative total; it is not our spend."""
    # Opens at 5,000,000 input tokens from a parent; its first request added 2,000; the last line repeats a reading.
    second = ("2026-08-05T10:00:03Z", _usage(5_005_000, 4_002_000, 750), _usage(3_000, 2_000, 50))
    reqs = _PC.request_usage(_events(_write(tmp, "rollout-fork.jsonl", [
        _meta_line("2026-08-05T10:00:00Z", "sess-b", forked_from="sess-a"), _model_line("2026-08-05T10:00:01Z", "gpt-5.6-sol"),
        _token_line("2026-08-05T10:00:02Z", _usage(5_002_000, 4_000_000, 700), _usage(2_000, 1_500, 100)),
        _token_line(*second), _token_line(*second)])))
    # NOT 5,005,000 (the cumulative counter) and NOT 8,000 (last_token_usage summed with the repeat).
    assert [sum(r["usage"][k] for r in reqs) for k in ("input_tokens", "output_tokens")] == [5_000, 150]
    # And the inherited baseline really is in the file, unspent by us.
    assert reqs[-1]["cumulative"]["input_tokens"] == 5_005_000


# ------------------------------------------------------ requests across files
@pytest.mark.parametrize("meta,child_model,shown", [
    (True, "gpt-5.6-luna", ["TOTAL   requests=4  input=400,000 (fresh 40,000)  output=4,000", "TOTAL COST (API list rates): $0.0200",
                            "1 replies, mean 1.0s"]),
    (True, "gpt-5.6-terra", ["MODEL gpt-5.6-luna   (3 requests)", "MODEL gpt-5.6-terra   (1 requests)"]),
    (True, None, ["MODEL gpt-5.6-luna   (3 requests)", "MODEL (unattributed)   (1 requests)"]),
    (False, "gpt-5.6-luna", ["TOTAL   requests=7 ", "TOTAL COST (API list rates): $0.0350", "2 replies, mean 1.0s"]),
])
def test_a_replayed_request_counts_once_across_files(tmp, capsys, meta, child_model, shown):
    tokens = [_token_line("2026-09-01T10:00:00Z", _usage(n * 100_000, n * 90_000, n * 1_000), _usage(100_000, 90_000, 1_000)) for n in (1, 2, 3)]
    start = {"timestamp": "2026-09-01T09:59:59Z", "type": "event_msg", "payload": {"type": "task_started"}}
    parent = [_meta_line("2026-09-01T09:00:00Z", "s-1"), _model_line("2026-09-01T09:00:00Z", "gpt-5.6-luna"), start, *_COMPACTION, *tokens[:2]]
    child = [_meta_line("2026-09-01T10:00:00Z", "s-1", forked_from="t-parent"), start, *_COMPACTION, *tokens[:2]]
    child += ([_model_line("2026-09-01T10:00:01Z", child_model)] if child_model else []) + tokens[2:]
    _write(tmp, "parent.jsonl", parent[not meta:])
    _write(tmp, "child.jsonl", child[not meta:])
    assert _PC.main([tmp, "--cache", "--and", "--reply-latency"]) == 0
    text = capsys.readouterr().out
    assert all(line in text for line in shown), text


def test_websearch_lists_a_search_end_without_calls_and_a_replayed_call_once(tmp, capsys):
    _write(tmp, "calls.jsonl", [_SEARCH, _SEARCH, _SEARCH_END])
    _write(tmp, "ends.jsonl", [_SEARCH_END])
    meta, model, tok = _meta_line("2026-12-01T10:00:00Z", "s-1"), _model_line("2026-12-01T10:00:00Z", "gpt-5.6-luna"), _tok(5, (1000, 0, 100))
    _write(tmp, "parent.jsonl", [meta, model, _SEARCH, tok])
    _write(tmp, "fork.jsonl", [{**meta, "payload": {**meta["payload"], "forked_from_id": "t-0"}}, _SEARCH, tok, model])
    assert _PC.main([tmp, "--websearch"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("\n4 web searches")


def _used(second, response_id, *usage):
    return {"timestamp": _ts(second), "type": "token_usage_record", "payload": {"response_id": response_id, "usage": _usage(*usage)}}


_CUT = [_model_line(_ts(0), "gpt-5.6-luna"), _used(1, "r1", 1000, 0, 10), _tok(2, (1000, 0, 10)), _used(3, "r2", 5000, 0, 400)]


@pytest.mark.parametrize("records, requests, tokens", [
    (_CUT, 2, "6,000"),  # killed at the file's end, before the next turn, and before the next request
    ([*_CUT, _at(20, "task_started"), _used(21, "r3", 200, 0, 5), _tok(22, (1200, 0, 15), (200, 0, 5))], 3, "6,200"),
    ([*_CUT, _used(21, "r3", 200, 0, 5), _tok(22, (1200, 0, 15), (200, 0, 5))], 3, "6,200"),
    ([*_CUT, _used(21, "r3", 200, 0, 5), _tok(22, (6200, 0, 415), (200, 0, 5))], 3, "6,200"),  # a later total that holds the cut request too
    ([*_CUT, _tok(4, (1000, 0, 10)), _tok(5, (6000, 0, 410), (5000, 0, 400)), _at(6, "task_complete")], 2, "6,000"),  # reported after a repeat
    ([*_CUT, _SEARCH, _at(20, "task_started")], 2, "6,000"),
])
def test_a_request_without_a_token_count_is_billed_once(tmp, records, requests, tokens):
    out = _util.run_main(_PC, tmp, [_write(tmp, "rollout.jsonl", records), "--cache"])[1]
    assert f"TOTAL   requests={requests}  input={tokens} " in out, out


@pytest.mark.parametrize("argv", [["--range", "5-2"], ["--range", "1,2"], ["--after", "99:99:99"], ["--before", "999999999999d"], ["--after", "99999999d"], ["--after", "x"]])
def test_an_impossible_bound_is_an_error_naming_it(tmp, argv):
    code, _out, err = _util.run_main(_PC, tmp, [_write(tmp, "rollout.jsonl", _CUT), *argv])
    assert code and "error: " in f"{code}{err}" and repr(argv[1]) in f"{code}{err}" and "want" in f"{code}{err}"


# ------------------------------------------------------------------ turns
_ST, _DONE = "task_started", "task_complete"
_TURNS = [_meta_line(_ts(0), "s-1"), _at(0.05, _DONE, turn_id="u0", duration_ms=4000), _model_line(_ts(0.1), "gpt-5.6-luna"),
          _at(1, _ST, turn_id="u1"), _tok(5, (1000, 0, 100)), _at(6, _DONE, turn_id="u1", duration_ms=5000),
          _at(60, _ST, turn_id="u2"), _tok(65, (2000, 0, 200)), _at(120, _ST, turn_id="u3"), _tok(125, (3000, 0, 300)),
          _at(126, _DONE, turn_id="u3", duration_ms=6000), _at(180, _ST, turn_id="u4"), _tok(185, (4000, 0, 400))]
_REPLIES = [_meta_line(_ts(0), "s-1"), _at(0, _ST, turn_id="u1"), _model_line(_ts(1), "gpt-5.6-luna"), _at(2, "user_message", message="first prompt"),
            _at(6, "reasoning", "response_item", summary=[]), _at(9, "agent_message", message="done"), _tok(10, (1000, 0, 100)), _at(11, _DONE),
            _at(60, _ST), _at(60.5, "item_completed", item={"type": "UserMessage", "content": [{"type": "Text", "text": "second prompt"}]}),
            _at(67, "item_completed", item={"type": "Reasoning"}), _at(68, "item_completed", item={"type": "AgentMessage"}),
            _tok(70, (2000, 0, 200)), _at(71, _DONE), _at(120, _ST), _at(121, "user_message", message="third prompt"),
            _tok(123, (3000, 0, 300)), _at(125, "agent_message", message="late"), _at(126, _DONE),
            # No value: a turn that ends before its request, a prompt with no task_started, a negative gap.
            _at(180, _ST), _at(181, "agent_message"), _at(182, _DONE), _tok(183, (4000, 0, 400)), _at(184, "user_message"),
            _at(185, "agent_message"), _tok(186, (5000, 0, 500)), _at(240, _ST), _at(239, "reasoning", "response_item"), _tok(241, (6000, 0, 600))]
_BUSY, _HTTP = {"message": "at\ncapacity", "codex_error_info": "server_overloaded"}, {"http_connection_failed": {"http_status_code": 503}}
_FAILED = [_at(0, _ST), _at(1, _DONE, turn_id="u1", error=_BUSY), _at(2, _ST), _at(3, _DONE, turn_id="u2", error={"message": [7], "codex_error_info": _HTTP}),
           _at(4, _ST), _at(5, "turn_aborted", turn_id="u3", reason="interrupted", error={"message": "gone"}), _at(6, _ST), _at(7, _DONE, turn_id="u4", error="x"),
           _at(8, "custom_tool_call_output", "response_item", output="Script failed")]
_ENDS = ["L2 10:00:01 TURN-END u1 0.0s ERROR(server_overloaded) at capacity",
         'L4 10:00:03 TURN-END u2 0.0s ERROR({"http_connection_failed": {"http_status_code": 503}})',
         "L6 10:00:05 TURN-ABORT u3 reason=interrupted ERROR(-) gone"]
_SPAN = [_meta_line(_ts(0), "s-1"), _at(0.1, _ST), _model_line(_ts(0.2), "gpt-5.6-luna"), _tok(5, (1000, 0, 100)),
         _tok(65, (2500, 0, 200), (1500, 0, 100)), _at(300, _DONE)]
_SEARCHED = [*_SPAN[:5], _at(70, "web_search_call", "response_item"), _tok(90.5, (2500, 0, 200), (1500, 0, 100)), _SPAN[5]]
_STATS = r"Start|End|Duration|Req span|Turns|BILLED"
_GROWTH = [_meta_line(_ts(0), "s-1"), _model_line(_ts(0.05), "gpt-5.6-luna"), _tok(0.1, (800, 0, 100), (800, 0, 100)), _at(0.2, _ST),
           _tok(5, (1800, 0, 200)), _tok(9, (3300, 1000, 300), (1500, 1000, 100)), _at(10, _DONE), _at(60, _ST),
           *[_tok(65 + n, (5300, 2500, 400), (2000, 1500, 100)) for n in (0, 2)], _at(70, _DONE)]
_GROWTH.insert(9, _SEARCHED[5])  # a search, then a snapshot that does not advance: no request row


@pytest.mark.parametrize("records,mode,rows,shown", [
    (_TURNS, "--turns", r"\d\d:|\d+ turns", ["10:00:00 u0 4.0s - started before this file", "10:00:06 u1 5.0s - complete",
                                             "10:01:00 u2 - - open", "10:02:06 u3 6.0s - complete", "10:03:00 u4 - - open",
                                             "4 turns (2 completed, 0 failed, 0 aborted, 2 open)"]),
    (_TURNS, "--stats", "Turns", ["Turns: 2 completed, 0 failed, 0 aborted, 2 open"]),
    (_FAILED, "--turns", r"\d\d:|\d+ turns", ["10:00:01 u1 0.0s - FAILED(server_overloaded)", f"10:00:03 u2 0.0s - FAILED({json.dumps(_HTTP)})",
                                              "10:00:05 u3 0.0s - ABORTED(interrupted)", "10:00:07 u4 0.0s - complete",
                                              "4 turns (1 completed, 2 failed, 1 aborted, 0 open)"]),
    (_FAILED, "--stats", "Turns", ["Turns: 1 completed, 2 failed, 1 aborted, 0 open"]),
    (_FAILED, "--timeline", ".*(END|ABORT)", [*_ENDS, "L8 10:00:07 TURN-END u4 0.0s"]),
    (_FAILED, "--errors", r"L|\d", [*_ENDS, "L9 10:00:08 FAILED", "4 failures"]),
    (_FAILED, "--shell-errors", r"L|\d", ["L9 10:00:08 FAILED", "1 failures"]),
    (_REPLIES, "--reply-latency", r"[\d.]+s |\d+ replies", ["6.0s 10:00:00 L2 first prompt", "7.0s 10:01:00 L9 second prompt",
                                                            "3.0s 10:02:00 L15 third prompt", "3 replies, mean 5.3s"]),
    (_SPAN, "--stats", _STATS, ["Start: 2026-09-01 10:00:00 UTC (event span)", "End: 2026-09-01 10:05:00 UTC (event span)",
                                "Duration: 5m 00s (wall, event span)", "Req span: 1m 00s (wall, request span)",
                                "Turns: 1 completed, 0 failed, 0 aborted, 0 open", "BILLED REQUESTS: 2 (see --cache for tokens and cost)"]),
    (_SEARCHED, "--stats", "Req|BILLED", ["Req span: 1m 26s (wall, request span)", "BILLED REQUESTS: 2 (see --cache for tokens and cost)"]),
    (_SPAN[:2] + _SPAN[5:], "--stats", "Duration|Req|BILLED", ["Duration: 5m 00s (wall, event span)"]),
    (_GROWTH, "--context-growth", r"\d|Total", ["1 - 10:00:00 gpt-5.6-luna 800 100", "2 1 10:00:05 gpt-5.6-luna 1,000 100 +200",
                                                "3 1 10:00:09 gpt-5.6-luna 1,500 100 +500", "4 2 10:01:05 gpt-5.6-luna 2,000 100 +500",
                                                "1 10:00:09 L6 1,500 100 +1,500", "2 10:01:05 L9 2,000 100 +500",
                                                "Total: 2 turns, final context: 2,000 input tokens"]),
])
def test_turn_reports_match_claudit(tmp, capsys, records, mode, rows, shown):
    assert _PC.main([_write(tmp, "rollout.jsonl", records), mode]) == 0
    got = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert [line for line in got if re.match(rows, line)] == shown, got


# ------------------------------------------------------------- extraction
def test_exec_command_string_survives_js_quoting():
    """The command lives inside a JS literal with mixed quoting and escapes."""
    src = r"""const r = await tools.exec_command({cmd:"grep -n \"x\" a.py && echo \'done\'","workdir":"/root","yield_time_ms":10000}); text(r.output)"""
    assert [_PC.js_string_value(src, key) for key in ("cmd", "workdir", "missing")] == ["grep -n \"x\" a.py && echo 'done'", "/root", None]


def test_js_string_preserves_windows_paths_and_unknown_escapes():
    src = r'tools.exec_command({cmd:"rg \\d+ C:\\Users\\me\\src", workdir:"C:\\work"})'
    assert _PC.js_string_value(src, "cmd") == r"rg \d+ C:\Users\me\src"
    assert _PC.js_string_value(src, "workdir") == r"C:\work"
    assert _PC.js_string_value(r'{cmd:"\u0041\x42\q"}', "cmd") == "AB\\q"


def test_exec_apis_lists_every_tool_in_first_seen_order():
    src = "tools.apply_patch({}); tools.exec_command({}); tools.apply_patch({})"
    assert _PC.exec_apis(src) == ["apply_patch", "exec_command"]


def test_failed_script_output_is_classified_as_an_error():
    got = [_PC.classify("response_item", {"type": "custom_tool_call_output", "output": [{"type": "input_text", "text": text}]})[1]
           for text in ("Script completed\nfine", "Script failed\nboom", "Script running with cell ID 15")]
    assert [(g["ok"], g["bg"]) for g in got] == [(True, False), (False, False), (True, True)]


def test_tool_calls_pair_with_their_outputs_by_call_id(tmp):
    evs = _events(_write(tmp, "rollout-pairs.jsonl", [
        _at(0, "custom_tool_call", "response_item", name="exec", call_id="call_1", input='tools.exec_command({cmd:"ls"})'),
        _at(1, "custom_tool_call_output", "response_item", call_id="call_1", output=[{"type": "input_text", "text": "Script completed"}]),
        _at(2, "custom_tool_call", "response_item", name="exec", call_id="call_2", input='tools.exec_command({cmd:"pwd"})')]))
    calls = [e for e in evs if e["kind"] == "tool_call"]
    assert len(calls) == 2, len(calls)
    assert calls[0].get("result") is not None and calls[0]["cmd"] == "ls"
    assert calls[1].get("result") is None  # orphan: --tool-orphans finds this


def test_same_basename_files_do_not_merge_usage_or_tool_pairs(tmp):
    paths = []
    for index, model in enumerate(("gpt-5.6-sol", "gpt-5.6-terra")):
        os.makedirs(os.path.join(tmp, str(index)))
        paths.append(_write(os.path.join(tmp, str(index)), "rollout-same.jsonl", [
            _meta_line(_ts(index), "s%d" % index), _model_line(_ts(index), model), _tok(index, (1000 + index, 0, 10), (1000 + index, 0, 10)),
            _at(index, "custom_tool_call", "response_item", name="exec", call_id="reused", input='tools.exec_command({cmd:"cmd%d"})' % index),
            _at(index, "custom_tool_call_output", "response_item", call_id="reused", output="result%d" % index)]))
    evs = _PC.extract_events(paths)
    _PC.backfill_models(evs)
    _PC.link_pairs(evs)
    assert {r["model"] for r in _PC.request_usage(evs)} == {"gpt-5.6-sol", "gpt-5.6-terra"}
    assert [c["result"]["text"] for c in evs if c["kind"] == "tool_call"] == ["result0", "result1"]


def test_stats_tool_usage_counts_one_entry_per_call():
    payloads = [{"type": "custom_tool_call", "name": "exec", "input": "tools.exec_command({}); tools.whoami({})"},
                {"type": "custom_tool_call", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "function_call", "name": "shell", "arguments": "{}"}]
    kinds = [_PC.classify("response_item", p) for p in payloads]
    lines = []
    _PC.mode_stats([{"kind": k, "ts": None, "src": "f", **d} for k, d in kinds], None, lines.append)
    text = "\n".join(lines)
    assert "Tool calls: 3" in text, text
    assert text.split("TOOL USAGE:")[1].split() == ["exec_command", "1", "apply_patch", "1", "shell", "1"], text


def test_session_id_glob_characters_are_literal(tmp, monkeypatch):
    literal = _write(tmp, "rollout-id[1].jsonl", [_meta_line("2026-08-05T10:00:00.000Z", "literal")])
    _write(tmp, "rollout-id1.jsonl", [_meta_line("2026-08-05T10:00:00.000Z", "wildcard")])
    monkeypatch.setattr(_PC, "DEFAULT_ROOT", tmp)
    assert _PC.resolve_target("id[1]") == [literal]


def test_malformed_lines_are_skipped_not_fatal(tmp):
    """Rollouts are appended to live; a torn final line must not crash a read."""
    path = os.path.join(tmp, "rollout-torn.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join([json.dumps(_meta_line(_ts(0), "s")), "", "{not json at all", json.dumps(_at(1, "user_message", message="hi")),
                            '{"timestamp": "2026-08-05T10:00:02.0']))  # the last a torn write
    kinds = [e["kind"] for e in _events(path)]
    assert "meta" in kinds and "user" in kinds, kinds


def test_timestamps_normalize_to_utc():
    got = _PC.parse_ts("2026-08-05T10:00:00.000Z")
    assert got is not None and got.hour == 10 and got.utcoffset().total_seconds() == 0
    assert _PC.parse_ts(None) is None
    assert _PC.parse_ts("not a time") is None


def test_forks_mode_reports_shared_ids_and_inherited_baselines(tmp):
    first = _usage(1000, 0, 10)
    _write(tmp, "rollout-parent.jsonl", [_meta_line(_ts(0), "shared-id"), _model_line(_ts(1), "gpt-5.6-sol"), _token_line(_ts(2), first, first)])
    # A fork keeps the PARENT's session_id.
    _write(tmp, "rollout-child.jsonl", [_meta_line(_ts(3600), "shared-id", forked_from="shared-id"), _model_line(_ts(3601), "gpt-5.6-sol"),
                                        _token_line(_ts(3602), _usage(4_000_000, 3_000_000, 500), _usage(500, 200, 5))])
    for name in ("old-1", "old-2"):  # an older rollout has no session_id
        _write(tmp, f"{name}.jsonl", [{"timestamp": _ts(0), "type": "session_meta", "payload": {"id": name}}])
    lines = []
    _PC.mode_forks(_PC.extract_events(_PC.resolve_target(tmp)), None, lines.append)
    text = "\n".join(lines)
    assert "distinct session ids:3" in text and "None" not in text, text
    assert "shared-id" in text and "in 2 files" in text and "inherited from parent" in text, text
    # total_tokens 4,000,500 at the first snapshot, less its own 505.
    assert "3,999,995" in text, text
