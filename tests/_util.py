"""Shared helpers for the parser suites.

Not a suite itself -- pytest only collects `test_*.py`.

Stdlib and pytest only, and OS-agnostic: these suites run on Linux, macOS and
Windows in CI, and a POSIX-only assumption here would be a platform failure
reported as a test failure.
"""
import glob
import importlib.util
import os
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(_PROJECT_ROOT / "session_parsers")
"""The package directory. The suites load a parser by path rather than by
import so that a broken `__init__` cannot mask a parser defect as an
ImportError."""

CLAUDE = os.path.expanduser("~/.claude")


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


def transcripts(limit=None, min_size=0):
    """Real Claude session transcripts on this box, smallest first.

    Empty on a machine that has none -- CI runners included -- so a suite that
    wants one must skip rather than fail when the list comes back empty.
    """
    found = [p for p in glob.glob(os.path.join(CLAUDE, "projects", "**", "*.jsonl"),
                                  recursive=True)
             if os.path.getsize(p) >= min_size]
    found.sort(key=os.path.getsize)
    return found[-limit:] if limit else found


class Skipped(pytest.skip.Exception):
    """Raised by a test that cannot hold on this platform: the one skip conftest.py allows."""


def skip(reason):
    """End the running test as skipped, with a reason the log will show."""
    # pylint: disable-next=unused-variable
    __tracebackhide__ = True  # pytest reports the skip at the test's line, not here
    raise Skipped(reason)
