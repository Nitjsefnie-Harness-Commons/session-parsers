"""parse_codex's item_completed events, each as the kind its own event has in a rollout of `legacy` history mode."""
import shlex
from collections import defaultdict
from collections.abc import Callable
from urllib.parse import unquote


def seconds(duration: dict | None) -> float | None:
    return duration.get("secs", 0) + duration.get("nanos", 0) / 1e9 if duration else None


def web(action: object, fields: dict) -> tuple[str, dict]:
    """A search, or a page opened or looked through, which is none and has no fee."""
    action = action if isinstance(action, dict) else {}
    fields.setdefault("query", action.get("query"))
    if action.get("type") in (None, "search"):
        return "websearch", fields
    return "webpage", fields | {"action": action["type"], "url": action.get("url") or fields["query"]}


def _command(item: dict) -> tuple[str, dict]:
    argv = [str(part) for part in item.get("command") or []]
    shell = len(argv) == 3 and argv[1].startswith("-")  # as `/bin/bash -lc SCRIPT`
    return "command", {
        "call_id": item.get("id"), "tool": "exec", "apis": ["exec_command"],  # what --tool finds the call by
        "cmd": argv[2] if shell else shlex.join(argv), "workdir": unquote(str(item.get("cwd") or "")).removeprefix("file://"),
        "ok": item.get("status") == "completed", "text": item.get("aggregated_output") or "",
        "exit": item.get("status") if item.get("exit_code") is None else f"exit={item['exit_code']}"}


def classify(payload: dict, text_of: Callable[[object], str]) -> tuple[str, dict]:
    item = payload.get("item")
    item = item if isinstance(item, dict) else {}
    kind = item.get("type")
    if kind == "CommandExecution":
        return _command(item)
    if kind == "Reasoning":
        summary = item.get("summary_text")
        return ("thinking", {"text": text_of(summary)}) if summary else ("reasoning_raw", {"summary": 0})
    if kind == "AgentMessage":
        return "assistant", {"text": text_of(item.get("content")), "phase": item.get("phase")}
    if kind == "UserMessage":
        return "user", {"text": text_of(item.get("content"))}
    if kind == "FileChange":
        changes = item.get("changes")
        changes = changes if isinstance(changes, dict) else {}
        return "patch", {"call_id": item.get("id"), "turn_id": payload.get("turn_id"), "ok": item.get("status") == "completed",
                         "stderr": item.get("stderr") or "", "changes": changes, "paths": sorted(changes.keys())}
    if kind == "WebSearch" or kind == "Extension" and item.get("kind") == "web.search":
        return web(item.get("action"), {"call_id": item.get("id"), "query": item.get("query"), "hits": len(item.get("results") or [])})
    if kind == "SubAgentActivity":
        return "subagent", {"agent_path": item.get("agent_path"), "thread_id": item.get("agent_thread_id"),
                            "event_kind": item.get("kind"), "call_id": item.get("id")}
    if kind == "McpToolCall":
        return "mcp", {"call_id": item.get("id"), "server": item.get("server"), "mcp_tool": item.get("tool"), "args": item.get("arguments"),
                       "duration_s": seconds(item.get("duration")), "ok": item.get("status") == "completed"}
    return ("compact_evt", {}) if kind == "ContextCompaction" else ("other", {})


def commands(events: list[dict], source_key: Callable[[dict], str]) -> list[dict]:
    """Every command that ran: a file's command items and its calls still running, or its calls where it has no items."""
    ran: dict[str, set[str]] = defaultdict(set)
    for ev in events:
        if ev["kind"] == "command":
            ran[source_key(ev)].add(ev["cmd"])

    def listed(ev: dict) -> bool:
        if ev["kind"] != "tool_call" or not ev.get("cmd"):
            return ev["kind"] == "command"
        items, result = ran.get(source_key(ev)), ev.get("result")
        return items is None or (result is None or result["bg"]) and ev["cmd"] not in items
    return [ev for ev in events if listed(ev)]
