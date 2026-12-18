"""Suite for parse_session.py --cache cost pricing.

Each request is priced the way claudit prices it: at the rates of its own
model, timestamp and message.provider, with long-context bands, unsplit cache
writes at the 1h rate and the web-search fee. Expected costs are claudit's.
"""
import json
import os

import pytest

import _util

_PS = _util.load(_util.script("parse_session.py"))
M = 1_000_000
_SONNET5_ALL = {"input_tokens": M, "cache_creation_input_tokens": 2 * M, "cache_read_input_tokens": M, "output_tokens": M,
                "cache_creation": {"ephemeral_5m_input_tokens": M, "ephemeral_1h_input_tokens": M}}
# (model, timestamp, usage, message.provider or one per record, claudit's cost); the first six are the issue's snippet.
_ROWS = [
    ("claude-opus-5-5", "2026-12-01T10:00:01.000Z", {"input_tokens": M, "cache_read_input_tokens": M}, None, 4.20),
    ("claude-haiku-5-5", "2026-12-01T10:00:02.000Z", {"input_tokens": M, "cache_read_input_tokens": M}, None, 0.55),
    ("claude-opus-4-7", "2026-12-01T10:00:03.000Z", {"cache_creation_input_tokens": M}, None, 10.00),
    ("claude-opus-4-7", "2026-12-01T10:00:04.000Z", {"server_tool_use": {"web_search_requests": 100}}, None, 1.00),
    ("claude-sonnet-5-5", "2026-09-01T10:00:05.000Z", {"cache_read_input_tokens": M}, None, 0.20),
    ("claude-sonnet-5-5", "2026-12-01T10:00:06.000Z", {"cache_read_input_tokens": M}, None, 0.10),
    ("claude-opus-5-20260101", "2026-07-30T00:00:00Z", {"output_tokens": M}, None, 25.00),
    ("claude-sonnet-5-20260701", "2026-07-15T00:00:00Z", _SONNET5_ALL, None, 18.70),
    ("claude-sonnet-5-20260701", "2026-10-01T00:00:00Z", _SONNET5_ALL, None, 18.70),
    ("claude-sonnet-4-5", "2026-07-15T00:00:00Z", {"output_tokens": M}, None, 15.00),
    ("claude-xyz-9", "2026-07-30T00:00:00Z", {"output_tokens": M}, None, 25.00),
    ("claude-opus-9", "2026-07-30T00:00:00Z", {"output_tokens": M}, None, 20.00),
    ("openai/gpt-oss-120b", "2026-12-01T00:00:00Z", {"input_tokens": M, "output_tokens": M}, "Groq", 0.75),
    ("minimax-m3-1-flash", "2026-12-05T16:00:00Z", {"input_tokens": M}, "Minimax", 0.075),
    ("glm-5", "2026-06-01T00:00:00Z", {"input_tokens": M}, "GMICloud", 0.60),
    ("local/qwen3-coder", "2026-12-01T00:00:00Z", {"input_tokens": M, "output_tokens": M}, None, 0.00),
    ("bonsai-2-27b", "2026-12-01T00:00:00Z", {"input_tokens": M, "output_tokens": M}, None, 0.00),
    ("claude-opus-4-7", "2026-12-01T00:00:00Z", {"input_tokens": M, "server_tool_use": "x"}, 5, 5.00),
    ("claude-haiku-5-5", "2026-12-01T00:00:00Z", {"input_tokens": 50_000, "cache_read_input_tokens": 60_000}, None, 0.028),
    ("claude-haiku-5-5", "2026-12-01T00:00:00Z", {"input_tokens": 30_000, "cache_creation_input_tokens": 80_000, "cache_creation": {
        "ephemeral_5m_input_tokens": 40_000, "ephemeral_1h_input_tokens": 40_000}}, None, 0.08),
    ("claude-sonnet-5-5", "2026-10-07T18:54:34Z", {"cache_read_input_tokens": M}, None, 0.20),
    ("claude-sonnet-5-5", "2026-10-07T18:54:35Z", {"cache_read_input_tokens": M}, None, 0.10),
    ("openai/gpt-oss-120b", "2026-12-01T00:00:00Z", {"input_tokens": M, "output_tokens": M}, [None, "Groq"], 0.75),
]
_FALLBACK = ("claude-xyz-9", "claude-opus-9")


def _report(tmp, rows):
    path = os.path.join(tmp, "s.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for n, (model, ts, usage, provider, _cost) in enumerate(rows):
            for k, each in enumerate(provider if isinstance(provider, list) else [provider]):
                msg = {"id": f"msg_{n}_{k}", "role": "assistant", "model": model, "provider": each, "usage": usage,
                       "content": [{"type": "text", "text": "hi"}]}
                fh.write(json.dumps({"type": "assistant", "uuid": f"a{n}_{k}", "requestId": f"req_{n}", "timestamp": ts,
                                     "message": msg}) + "\n")
    return _PS.compute_cache(_PS.extract_events(path)[1])


def _request_cost(report, n):
    return next(float(line.rsplit("$", 1)[1]) for line in report.splitlines() if f" req_{n} " in line)


def _category_cost(report, label):
    for line in report.splitlines():
        if line.strip().startswith(label):
            return float(line.split("$")[1].split()[0])
    raise AssertionError(f"no {label!r} cost line in report:\n{report}")


@pytest.mark.parametrize("row", _ROWS, ids=lambda row: f"{row[0]}@{row[1][:10]}")
def test_each_request_is_priced_at_claudits_rate(tmp, row):
    report = _report(tmp, [row])
    assert _request_cost(report, 0) == row[4]
    assert (f"NOTE: no rate row matched {row[0]} " in report) == (row[0] in _FALLBACK)


@pytest.mark.parametrize(("rows", "booked"), [
    (_ROWS[:6], {"Fresh input": 4.50, "Cache create 5m": 0.00, "Cache create 1h": 10.00, "Cache read": 0.55, "Output": 0.00, "Web search": 1.00, "TOTAL": 16.05}),
    (_ROWS[8:9], {"Fresh input": 2.00, "Cache create 5m": 2.50, "Cache create 1h": 4.00, "Cache read": 0.20, "Output": 10.00})], ids=["the issue snippet", "a split cache write"])
def test_each_cost_category_gets_its_own_line(tmp, rows, booked):
    report = _report(tmp, rows)
    assert [_request_cost(report, n) for n in range(len(rows))] == [row[4] for row in rows]
    assert {label: _category_cost(report, label) for label in booked} == booked
    assert "NOTE" not in report


@pytest.mark.parametrize(("split", "shown"), [
    ({}, ["1,000,000", "0"]),
    ({"ephemeral_5m_input_tokens": 400_000, "ephemeral_1h_input_tokens": 100_000}, ["600,000", "400,000"]),
    ({"ephemeral_5m_input_tokens": 300_000, "ephemeral_1h_input_tokens": 700_000}, ["700,000", "300,000"])], ids=["unsplit", "partly split", "split"])
def test_top_tables_show_a_cache_write_in_the_column_it_was_priced_at(tmp, split, shown):
    report = _report(tmp, [("claude-opus-4-7", "2026-12-01T10:00:03Z", {"cache_creation_input_tokens": M, "cache_creation": split}, None, 0)])
    by_output, by_create = [line.split()[4:9] for line in report.splitlines() if " req_0 " in line]
    assert (by_output[2:4], by_create[:2]) == (shown, shown), report
