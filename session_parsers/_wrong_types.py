"""The parsers' repair of values of the wrong type, once a step has failed on one."""
import sys
from collections.abc import Callable

BAD_RECORD = (ArithmeticError, AttributeError, LookupError, TypeError, ValueError)

# The types a value may have; the empty value of the first replaces any other.
_TEXT = (str,)
_TEXT_OR_NULL = (str, type(None))
_COUNT = (int, float)
_COUNT_OR_NULL = (int, float, type(None))
_EACH = None  # every key


class _Whole(dict):
    """The table of an object that one wrong value empties."""


class _ByTool(dict):
    """The table of a tool's input, per tool name: a key no mode reads is that tool's own data."""


_ANY_TOOL = dict.fromkeys(("command", "file_path", "path"), _TEXT)  # what --path reads
_EDIT = _ANY_TOOL | dict.fromkeys(("old_string", "new_string"), _TEXT)
_WRITE = _ANY_TOOL | {"content": _TEXT}
_FETCH = _ANY_TOOL | {"url": _TEXT}
_TASK = _ANY_TOOL | dict.fromkeys(("task_id", "shell_id", "taskId"), _TEXT_OR_NULL)

SESSION = {
    **dict.fromkeys(("ts", "uuid", "tool_use_id", "model", "content"), _TEXT_OR_NULL),
    **dict.fromkeys(("tool_name", "detail", "agent_prompt", "operation"), _TEXT),
    "tool_input": _ByTool({
        _EACH: _ANY_TOOL, "Edit": _EDIT, "Write": _WRITE, "WebFetch": _FETCH,
        "NotebookEdit": _ANY_TOOL | {"notebook_path": _TEXT},
        **dict.fromkeys(("TaskStop", "TaskOutput", "GetTask"), _TASK),
    }),
    "usage": {
        **dict.fromkeys(("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"),
                        _COUNT_OR_NULL),
        "cache_creation": {_EACH: _COUNT_OR_NULL},
    },
    "raw": {
        **dict.fromkeys(("uuid", "parentUuid", "content"), _TEXT_OR_NULL),
        **dict.fromkeys(("durationMs", "messageCount"), _COUNT_OR_NULL),
        "compactMetadata": {"preTokens": _COUNT_OR_NULL},
        "attachment": {
            "type": _TEXT,
            **dict.fromkeys(("hookEvent", "hookName", "command", "stdout", "stderr", "decision"), _TEXT_OR_NULL),
        },
    },
}
SESSION_RECORD = {  # for --branches
    **dict.fromkeys(("timestamp", "uuid", "parentUuid"), _TEXT_OR_NULL),
    "message": {"usage": {"output_tokens": _COUNT_OR_NULL}},
}
WIRE = {
    "ts": (str, int, float, type(None)),
    **dict.fromkeys(("tool_call_id", "parent_tool_call_id", "model"), _TEXT_OR_NULL),
    **dict.fromkeys(("tool_name", "detail"), _TEXT),
    "tool_input": _ByTool({
        _EACH: _ANY_TOOL, "Edit": _EDIT, "StrReplaceFile": _EDIT, "Write": _WRITE, "WriteFile": _WRITE, "FetchURL": _FETCH,
        "Agent": _ANY_TOOL | {"description": _TEXT_OR_NULL, "prompt": _TEXT},
        "AgentSwarm": _ANY_TOOL | dict.fromkeys(("description", "prompt", "prompt_template"), _TEXT_OR_NULL),
    }),
    "token_usage": dict.fromkeys(("input_other", "output", "input_cache_read", "input_cache_creation"), _COUNT_OR_NULL),
}
PI = {
    **dict.fromkeys(("session_id", "call_id", "model"), _TEXT_OR_NULL),
    "cost": _COUNT_OR_NULL,
}
CODEX = {
    **dict.fromkeys(("session_id", "forked_from", "call_id", "model_name", "service_tier", "tool", "mcp_tool", "agent_path",
                     "event_kind", "response_id"), _TEXT_OR_NULL),
    **dict.fromkeys(("text", "input", "stderr"), _TEXT),
    **dict.fromkeys(("duration_ms", "ttft_ms"), _COUNT_OR_NULL),
    "total": _Whole({_EACH: _COUNT}),  # cumulative: a zero would bill the file's whole count again
    "last": {_EACH: _COUNT},
    "error": {"message": _TEXT_OR_NULL},
    "rate_limits": {
        "plan_type": _TEXT_OR_NULL,
        "primary": dict.fromkeys(("used_percent", "window_minutes"), _COUNT_OR_NULL),
    },
    "changes": {_EACH: dict.fromkeys(("type", "content", "unified_diff"), _TEXT_OR_NULL)},
}


class Repairs:
    def __init__(self, table: dict, settle: Callable[..., object] | None = None):
        """`settle` redoes what the loader derived from a repaired value."""
        self.table = table
        self.settle = settle
        self.reset()

    def reset(self) -> None:
        self.active = False
        self.ignored: set[tuple] = set()
        self.told = 0  # ignored values a note has already counted

    def run(self, loaded: tuple[list[dict], ...], step: Callable, *args, **kwargs):
        """`step(...)`; if a value fails it, repair the `loaded` lists and run it once more."""
        if not self.active:
            try:
                return step(*args, **kwargs)
            except BAD_RECORD:
                self.active = True
                for items in loaded:
                    self.reread(items)
                if self.settle:
                    self.settle(*loaded)
        try:
            return step(*args, **kwargs)
        finally:
            count, self.told = len(self.ignored) - self.told, len(self.ignored)
            if count:
                values = "1 value of the wrong type was" if count == 1 else f"{count} values of the wrong type were"
                print(f"note: {values} ignored", file=sys.stderr)

    def order(self, events: list[dict], meta_events: list[dict], *steps: Callable) -> tuple[list[dict], list[dict]]:
        """Sort both loaded lists by time, then run each of `steps` on the events."""
        loaded = events, meta_events
        for items in loaded:
            self.reread(items)
            self.run(loaded, items.sort, key=lambda e: e.get("ts") or "￿")
        for step in steps:
            self.run(loaded, step, events)
        return loaded

    def reread(self, items: list[dict]) -> list[dict]:
        if self.active:
            for item in items:
                self.mend(item, self.table, (item.get("path") or item.get("src") or item.get("file"), item["line"]))
        return items

    def mend(self, record: dict, table: dict, place: tuple) -> bool:
        """Whether a value of a type `table` does not accept was emptied."""
        mended = False
        for key in list(record) if _EACH in table else table:
            if key not in record:
                continue
            value, accepted = record[key], table.get(key) or table[_EACH]
            if isinstance(accepted, _ByTool):
                accepted = accepted.get(record["tool_name"], _ANY_TOOL)
            if isinstance(accepted, dict):
                if isinstance(value, dict) and self.mend(value, accepted, place) and isinstance(accepted, _Whole):
                    record[key] = {}
                if value is None or isinstance(value, dict):
                    continue
                empty = {}
            elif isinstance(value, accepted):
                continue
            else:
                empty = accepted[0]()
            # Several events can share a value, and a mode can read it again: it counts once.
            self.ignored.add((place, "ts" if key == "timestamp" else key, repr(value)))
            record[key] = empty
            mended = True
        return mended
