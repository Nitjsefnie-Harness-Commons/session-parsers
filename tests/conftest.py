import os

import pytest

import _util


@pytest.fixture
def tmp(tmp_path):
    return os.path.realpath(tmp_path)  # macOS spells /var as /private/var


@pytest.fixture(autouse=True)
def _suite_process(monkeypatch):
    # Each suite ran from the repository root with stdin=DEVNULL.
    monkeypatch.chdir(os.path.dirname(_util.SCRIPTS))
    try:
        saved = os.dup(0)
    except OSError:  # fd 0 closed: the null device below then takes slot 0
        saved = None
    null = os.open(os.devnull, os.O_RDONLY)
    if null != 0:
        os.dup2(null, 0)
        os.close(null)
    else:
        os.set_inheritable(0, True)  # dup2 above does this; os.open does not
    yield
    if saved is None:
        os.close(0)
    else:
        os.dup2(saved, 0)
        os.close(saved)


def _fail_foreign_skip(report, excinfo):
    if report.skipped and not (excinfo and excinfo.errisinstance(_util.Skipped)):
        where = "{}:{}: {}".format(*report.longrepr) if isinstance(report.longrepr, tuple) else report.longrepr
        report.outcome = "failed"
        report.longrepr = f"a skip other than _util.skip: {where}"
    return report


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    return _fail_foreign_skip((yield), call.excinfo)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    return _fail_foreign_skip((yield), None)
