"""parse_wire --edits: one listing per edit and per-file line counts, by claudit's line rule."""
import importlib
import importlib.util
from collections import defaultdict
from collections.abc import Callable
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


# pylint: disable-next=protected-access
_line_count = _sibling("_session_edit_churn")._line_count


def _call_edits(inp: dict) -> list:
    """A legacy `edit` (one object or a list), else kimi-code's old_string/new_string as one edit."""
    if "edit" not in inp and ("old_string" in inp or "new_string" in inp):
        return [{"old": inp.get("old_string"), "new": inp.get("new_string")}]
    edits = inp.get("edit", [])
    return edits if isinstance(edits, list) else [edits] if edits else []


def compute(events: list[dict], short_time: Callable[[float | str], str], verbose: bool = False) -> str:
    """Summarize all StrReplaceFile and Edit calls; an errored call counts as an edit but changed no lines."""
    lines = ["EDITS", "=" * 40]
    per_file: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "added": 0, "removed": 0})
    total_count = 0

    for e in events:
        if not (e["type"] == "tool_call" and e.get(
                "tool_name") in ("StrReplaceFile", "Edit")):
            continue
        inp = e.get("tool_input", {})
        path = inp.get("path", "?")
        edits = _call_edits(inp)
        errored = bool((e.get("paired_result") or {}).get("is_error"))

        if edits:
            total_count += len(edits)
            per_file[path]["count"] += len(edits)

        for edit in edits:
            if not isinstance(edit, dict):
                continue
            old_text, new_text = (t if isinstance(t, str) else "" for t in map(edit.get, ("old", "new")))
            if not errored:
                per_file[path]["removed"] += _line_count(old_text)
                per_file[path]["added"] += _line_count(new_text)

            if verbose:
                old_preview = old_text
                new_preview = new_text
            else:
                old_preview = old_text[:100] + \
                    ("..." if len(old_text) > 100 else "")
                new_preview = new_text[:100] + \
                    ("..." if len(new_text) > 100 else "")
            lines.append(f"L{e['line']:<4} [{short_time(e['ts'])}] {path}{' [ERROR]' if errored else ''}")
            lines.append(f"  - {old_preview!r}")
            lines.append(f"  + {new_preview!r}")
            lines.append("")

    if total_count == 0:
        lines.append("(no edits found)")
        return "\n".join(lines)

    lines.append("PER-FILE SUMMARY")
    lines.append("-" * 40)
    lines.append(f"  {'edits':>5}  {'+lines':>7}  {'-lines':>7}  path")
    rows = sorted(per_file.items(
    ), key=lambda kv: (-kv[1]["count"], -(kv[1]["added"] + kv[1]["removed"])))
    for path, stat in rows:
        lines.append(
            f"  {stat['count']:>5}  {stat['added']:>7}  {stat['removed']:>7}  {path}")
    lines.append("")
    lines.append(f"TOTAL: {total_count} edits across {len(per_file)} files")
    return "\n".join(lines)
