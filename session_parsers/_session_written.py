"""parse_session --written: every path a session's tool calls and shell commands wrote or created.

A call that errored wrote nothing, bar a shell call whose result text starts with `Exit code N`: that
command ran, so it keeps its paths (claudit's rule). Records that are not the shape they should be are skipped.
"""
import importlib
import importlib.util
import json
import os
import re
from collections.abc import Callable, Iterable
from pathlib import Path


def _sibling(name: str):
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"no {name}.py beside {__file__}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_shell = _sibling("_shell_writes")
_FILE_TOOLS = {"Edit": ("file_path",), "Write": ("file_path",), "NotebookEdit": ("notebook_path", "file_path")}
_EXIT_CODE = re.compile(r"\s*Exit code \d+")
_ROOT = re.compile(r"^(?:.*\$\{?\w+\}?/|\./|~/)")
_SUFFIXES = (".jsonl", ".jsonl.xz")


def _records(path: str, open_text: Callable):
    with open_text(path) as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(record, dict):
                yield record


def _blocks(record: dict):
    message = record.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return [block for block in content if isinstance(block, dict)] if isinstance(content, list) else []


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block if isinstance(block, str) else str(block.get("text") or "")
            for block in content if isinstance(block, str) or (isinstance(block, dict) and block.get("type") == "text"))
    return ""


def _call_paths(name: str, args: dict, cwd: str) -> list[str]:
    if name in _FILE_TOOLS:
        path = next(filter(None, map(args.get, _FILE_TOOLS[name])), None)
        return [path] if isinstance(path, str) and path else []
    command = args.get("command")
    return _shell.write_paths(command, cwd) if name == "Bash" and isinstance(command, str) else []


def command_paths(command: str) -> list[str]:
    return _shell.write_paths(command, "")


def names_file(text: str, path: str) -> bool:
    """Whether a word of `text` spells `path`; either may be relative."""
    path = _ROOT.sub("", path)
    name = path.rpartition("/")[2]
    if not name or name not in text:
        return False
    words = re.findall(rf"[^\s'\"=<>|;&()]*{re.escape(name)}(?![\w/-]|\.\w)", text)
    return any(f"/{path}".endswith(f"/{word}") or f"/{word}".endswith(f"/{path}")
               for word in (_ROOT.sub("", spelled) for spelled in words))


def file_paths(path: str, open_text: Callable) -> set[str]:
    """The paths one transcript file's calls wrote, errored calls settled against their results."""
    calls: dict[str, tuple[str, dict, str]] = {}
    errored: dict[str, str] = {}
    for record in _records(path, open_text):
        cwd = record.get("cwd")
        cwd = cwd if isinstance(cwd, str) else ""
        for block in _blocks(record):
            ident = block.get("id") if block.get("type") in ("tool_use", "server_tool_use") else block.get("tool_use_id")
            if not isinstance(ident, str):
                continue
            if block.get("type") == "tool_result":
                if block.get("is_error"):
                    errored[ident] = _result_text(block.get("content"))
                else:
                    errored.pop(ident, None)
            elif isinstance(block.get("name"), str) and isinstance(block.get("input"), dict):
                calls[ident] = (block["name"], block["input"], cwd)
    written: set[str] = set()
    for ident, (name, args, cwd) in calls.items():
        if ident in errored and not (name == "Bash" and _EXIT_CODE.match(errored[ident])):
            continue
        written.update(_call_paths(name, args, cwd))
    return written


def with_subagents(files: Iterable[str]) -> list[str]:
    """`files` plus each one's `<stem>/subagents/*.jsonl[.xz]` companions not already among them."""
    out = list(files)
    known = {os.path.realpath(f) for f in out}
    for file in list(out):
        base = Path(file)
        stem = next((base.name[:-len(s)] for s in _SUFFIXES if base.name.endswith(s)), base.name)
        subagents = base.with_name(stem) / "subagents"
        for companion in sorted(subagents.iterdir()) if subagents.is_dir() else ():
            real = os.path.realpath(companion)
            if companion.name.endswith(_SUFFIXES) and real not in known:
                known.add(real)
                out.append(str(companion))
    return out


def written_paths(files: Iterable[str], open_text: Callable, existing: bool = False) -> list[str]:
    """Sorted, distinct paths written across `files` and their subagent transcripts; `existing` keeps those still on disk."""
    paths: set[str] = set()
    for file in with_subagents(files):
        paths |= file_paths(file, open_text)
    return sorted(p for p in paths if not existing or os.path.lexists(p))
