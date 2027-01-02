"""parse_wire --shell-errors, for kimi-cli's Shell and Kimi Code's Bash."""
import re
from collections.abc import Callable

TOOLS = ("Shell", "Bash")
_EXIT_RE = re.compile(r"\AExit code (\d+)")
_FAILED_RE = re.compile(r"Command failed with exit code: (-?\d+)\.?\s*\Z")  # ends kimi-cli's message, Kimi Code's output


def compute_errors(events: list[dict], short_time: Callable[[float | str], str]) -> str:
    """Shell calls that failed, each with its exit code when the result names one."""
    lines = ["SHELL ERRORS", "=" * 40]
    found = 0
    for e in events:
        if e["type"] != "tool_call" or e.get("tool_name") not in TOOLS:
            continue
        result = e.get("paired_result") or {}
        detail = result.get("detail", "") or ""
        is_error = bool(result.get("is_error"))
        exit_match = _EXIT_RE.match(detail)
        if is_error and not exit_match:
            exit_match = _FAILED_RE.search(f"{detail}\n{result.get('message') or ''}")
        if not is_error and (exit_match is None or int(exit_match[1]) == 0):
            continue
        found += 1
        inp = e.get("tool_input") or {}
        cmd_excerpt = (inp.get("command") or "").replace("\n", " ")[:120]
        lines.append(f"L{e['line']:<4} [{short_time(e['ts'])}]  {f'exit={int(exit_match[1])}' if exit_match else 'is_error'}")
        lines.append(f"    $ {cmd_excerpt}")
        if detail:
            lines.append(f"    out: {detail.replace('\n', ' ')[:200]}")
    lines.extend(["", f"Total: {found} shell errors"] if found else ["(no shell errors found)"])
    return "\n".join(lines)
