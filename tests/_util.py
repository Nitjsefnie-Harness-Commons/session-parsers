"""Shared helpers for the parser suites.

Not a suite itself -- pytest only collects `test_*.py`.

Stdlib and pytest only, and OS-agnostic: these suites run on Linux, macOS and
Windows in CI, and a POSIX-only assumption here would be a platform failure
reported as a test failure.
"""
import contextlib
import importlib.util
import io
import itertools
import json
import os
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(_PROJECT_ROOT / "session_parsers")
"""The package directory. The suites load a parser by path rather than by
import so that a broken `__init__` cannot mask a parser defect as an
ImportError."""

LONG_INT = "1" + "0" * 5000


def script(name):
    return str(_PROJECT_ROOT / "session_parsers" / name)


def load(path, name=None):
    """Import a parser by path without running its __main__ block."""
    name = name or ("mod_" + os.path.splitext(os.path.basename(path))[0]
                    .replace("-", "_"))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_jsonl(path, records, compact=False):
    """Write `records` (dicts, or raw strings verbatim) as one JSONL file; return `path`.

    `compact` drops the separator spaces, for probes that match exact bytes.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(rec if isinstance(rec, str)
                     else json.dumps(rec, separators=(",", ":") if compact else None))
            fh.write("\n")
    return path


def output_file(tmp, name, content=b"task stdout\n"):
    """An output file that exists, so never-read is not reported as expired."""
    out = os.path.join(tmp, name)
    Path(out).write_bytes(content)
    return out


def tool_use(ts, tuid, name, tool_input, **fields):
    """An assistant record of one tool call."""
    return {"type": "assistant", "timestamp": ts, "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": tuid, "name": name, "input": tool_input}]}, **fields}


def tool_result(ts, tuid, content, **fields):
    """The user record answering a `tool_use`."""
    return {"type": "user", "timestamp": ts, "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tuid, "content": content}]}, **fields}


def linked_events(parser, tmp, records):
    """(events, meta events) of `records`, as the reports take them."""
    events, meta = parser.extract_events(write_jsonl(os.path.join(tmp, "session.jsonl"), records))
    parser.annotate_parallel(events)
    parser.link_pairs(events)
    return events, meta


def report_row(report, prefix):
    """The first report line starting with `prefix`, stripped."""
    for line in report.splitlines():
        if line.strip().startswith(prefix):
            return line.strip()
    raise AssertionError(f"no {prefix!r} row in report:\n{report}")


def report_section(report, prefix):
    """The lines after the `prefix` one, up to a blank one."""
    lines = iter(report.splitlines())
    assert any(line.strip().startswith(prefix) for line in lines), f"no {prefix!r} section in report:\n{report}"
    return list(itertools.takewhile(str.strip, lines))


def report_cost(report, label):
    return float(report_row(report, label).split("$")[1].split()[0])


def run_main(module, tmp, argv):
    """Call `module.main()` as `parse_session.py argv` with HOME/USERPROFILE in `tmp`.

    Returns (exit_code, stdout, stderr); exit_code is None for success.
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
                code = module.main() or None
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


class Skipped(pytest.skip.Exception):
    """Raised by a test that cannot hold on this platform: the one skip conftest.py allows."""


def skip(reason):
    """End the running test as skipped, with a reason the log will show."""
    # pylint: disable-next=unused-variable
    __tracebackhide__ = True  # pytest reports the skip at the test's line, not here
    raise Skipped(reason)


WIRE_T, WIRE_NOTE = 1785000000000, "<task-notification>done</task-notification>"


def wire_text(text):
    return [{"type": "text", "text": text}]


def wire_context(text, kind, time):
    return {"type": "context.append_message", "message": {"role": "user", "content": wire_text(text) if isinstance(text, str) else text, "toolCalls": [], "origin": {"kind": kind}}, "time": time}


def wire_loop(time, step, **event):
    return {"type": "context.append_loop_event", "event": {"type": "step.begin", "turnId": "0", "step": step, **event}, "time": time}


def wire_usage(time, fresh, output, read):
    return {"type": "usage.record", "model": "kimi-code/k3", "usageScope": "turn", "time": time, "usage": {"inputOther": fresh, "output": output, "inputCacheRead": read, "inputCacheCreation": 0}}


def wire_kimi_code(steer_origin, t=WIRE_T):
    return [{"type": "metadata", "protocol_version": "1.4", "created_at": t},
            {"type": "turn.prompt", "input": wire_text("fix the bug"), "origin": {"kind": "user"}, "time": t + 1000},
            wire_context("fix the bug", "user", t + 1100), wire_context("<system-reminder>note</system-reminder>", "injection", t + 1200),
            wire_loop(t + 1300, 1), wire_loop(t + 5000, 1, type="content.part", part={"type": "text", "text": "looking"}),
            wire_usage(t + 6000, 1000, 10, 0), {"type": "turn.steer", "input": wire_text(WIRE_NOTE), "time": t + 7000} | steer_origin,
            wire_context(WIRE_NOTE, "background_task", t + 7100), wire_loop(t + 7200, 2),
            wire_loop(t + 9000, 2, type="content.part", part={"type": "text", "text": "done"}), wire_usage(t + 9500, 50, 5, 1000)]


def wire_legacy(ts, typ, **payload):
    return {"timestamp": 1782000000 + ts, "message": {"type": typ, "payload": payload}}


WIRE_TOKENS = {"input_other": 500, "output": 20, "input_cache_read": 0, "input_cache_creation": 0}
WIRE_LEGACY = [{"type": "metadata", "protocol_version": "1.10"}, wire_legacy(0, "TurnBegin", user_input="/status"),
               wire_legacy(0.02, "ContentPart", type="text", text="local reply"), wire_legacy(0.05, "TurnEnd"),
               wire_legacy(100, "TurnBegin", user_input="explain"), wire_legacy(100.5, "StepBegin", n=1),
               wire_legacy(103, "SteerInput", user_input=wire_text("briefly")), wire_legacy(110, "ContentPart", type="text", text="answer"),
               wire_legacy(111, "StatusUpdate", context_tokens=500, token_usage=WIRE_TOKENS, message_id="m1"), wire_legacy(112, "TurnEnd")]
