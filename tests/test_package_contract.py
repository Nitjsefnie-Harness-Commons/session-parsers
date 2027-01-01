"""Suite for the wheel's own contract: the parsers stay reachable once installed.

The parser suites load their target by path, so only this suite notices a
distribution that installs cleanly and cannot run.
"""
import inspect
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import _util

ROOT = Path(_util.SCRIPTS).parent
MODULES = ("parse_session", "parse_wire", "parse_codex", "parse_pi")


def _run(args, cwd):
    """Run the package from a cwd that is not the checkout, root on PYTHONPATH."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, env=env, check=False, timeout=120)


def test_every_module_reports_its_own_version(tmp):
    """Three tools with independent histories: one version cannot speak for all."""
    seen = {}
    for name in MODULES:
        r = _run(["-m", f"session_parsers.{name}", "--version"], tmp)
        assert r.returncode == 0, f"{name} --version exited {r.returncode}: {r.stderr}"
        out = (r.stdout + r.stderr).strip()
        assert name in out, f"{name} --version does not name itself: {out!r}"
        found = re.search(r"(\d+\.\d+\.\d+)", out)
        assert found, f"{name} --version prints no version: {out!r}"
        seen[name] = found.group(1)
    assert len(set(seen.values())) > 1, (
        f"every parser reports the same version {seen}; the per-module "
        "versions have been collapsed into the distribution's")


def test_every_module_has_a_main_the_entry_point_can_call(tmp):
    for name in MODULES:
        mod = _util.load(_util.script(f"{name}.py"), f"contract_{name}")
        main = getattr(mod, "main", None)
        assert callable(main), f"{name} has no callable main()"
        # setuptools console scripts call it with no arguments.
        assert all(p.default is not p.empty for p in inspect.signature(main).parameters.values()), f"{name}.main requires an argument"


def test_declared_console_scripts_resolve(tmp):
    """A typo here ships a wheel whose commands do not exist."""
    with open(ROOT / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    scripts = cfg["project"]["scripts"]
    assert scripts, "the wheel declares no commands"
    for command, target in scripts.items():
        module, _, func = target.partition(":")
        path = ROOT / (module.replace(".", os.sep) + ".py")
        assert path.is_file(), f"{command} points at missing module {module}"
        mod = _util.load(str(path), f"entry_{command.replace('-', '_')}")
        assert callable(getattr(mod, func, None)), (
            f"{command} points at {target}, which is not callable")


def test_the_help_names_the_installed_command(tmp):
    """The wheel installs `parse-session`, not a `parse_session.py` the examples could run."""
    for name in MODULES:
        command = name.replace("_", "-")
        code = f"import sys; sys.argv[0] = {command!r}; from session_parsers.{name} import main; main()"
        r = _run(["-c", code, "--help"], tmp)
        assert r.stdout.startswith(f"usage: {command} "), r.stdout + r.stderr
        assert not re.findall(rf"^(?:usage: | +){name}\.py .*$", r.stdout, re.MULTILINE)


def test_the_distribution_version_is_the_one_setuptools_reads(tmp):
    with open(ROOT / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    attr = cfg["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "session_parsers.__version__", attr
    init = (ROOT / "session_parsers" / "__init__.py").read_text(encoding="utf-8")
    found = re.search(r'^__version__\s*=\s*"(\d+\.\d+\.\d+)"', init, re.MULTILINE)
    assert found, "no SemVer __version__ in session_parsers/__init__.py"


def test_every_repository_document_a_source_names_exists(tmp):
    """Text that sends the reader to `docs/...` must send them somewhere (URLs skipped)."""
    named = re.compile(r"(?<![\w/.:-])(?:\.{1,2}/)?(docs/[\w./-]*\w)")
    missing = []
    for path in sorted(Path(_util.SCRIPTS).glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for found in named.finditer(text):
            if not (ROOT / found.group(1)).is_file():
                line = text.count("\n", 0, found.start()) + 1
                missing.append(f"{path.name}:{line}: {found.group(1)}")
    assert not missing, "sources name documents that do not exist: " + "; ".join(missing)


def test_the_package_ships_every_parser(tmp):
    with open(ROOT / "pyproject.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    assert cfg["tool"]["setuptools"]["packages"] == ["session_parsers"]
    for name in MODULES:
        assert (ROOT / "session_parsers" / f"{name}.py").is_file(), name
