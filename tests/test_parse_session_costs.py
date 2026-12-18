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
# (model, timestamp, usage, message.provider, claudit's cost); the first six are the issue's snippet.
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
]
_FALLBACK = ("claude-xyz-9", "claude-opus-9")


def _report(tmp, rows):
    path = os.path.join(tmp, "s.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        for n, (model, ts, usage, provider, _cost) in enumerate(rows):
            message = {"id": f"msg_{n}", "role": "assistant", "model": model, "provider": provider,
                       "content": [{"type": "text", "text": "hi"}], "usage": usage}
            fh.write(json.dumps({"type": "assistant", "uuid": f"a{n}", "requestId": f"req_{n}",
                                 "timestamp": ts, "message": message}) + "\n")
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


def test_the_issue_snippet_totals_claudits_cost(tmp):
    report = _report(tmp, _ROWS[:6])
    assert [_request_cost(report, n) for n in range(6)] == [row[4] for row in _ROWS[:6]]
    assert {label: _category_cost(report, label) for label in (
        "Fresh input", "Cache create 5m", "Cache create 1h", "Cache read", "Output", "Web search", "TOTAL")} == {
        "Fresh input": 4.50, "Cache create 5m": 0.00, "Cache create 1h": 10.00, "Cache read": 0.55,
        "Output": 0.00, "Web search": 1.00, "TOTAL": 16.05}
    assert "NOTE" not in report


def test_a_split_cache_write_books_each_ttl_on_its_own_line(tmp):
    report = _report(tmp, [_ROWS[8]])
    assert {label: _category_cost(report, label) for label in ("Fresh input", "Cache create 5m", "Cache create 1h",
            "Cache read", "Output")} == {"Fresh input": 2.00, "Cache create 5m": 2.50, "Cache create 1h": 4.00,
                                         "Cache read": 0.20, "Output": 10.00}
