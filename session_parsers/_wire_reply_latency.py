"""parse_wire --reply-latency windows, per file in line order."""
import importlib
import importlib.util
from itertools import groupby
from operator import itemgetter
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


_is_request = _sibling("_wire_turns").is_request
_SRC, _FILE_LINE = itemgetter("src"), itemgetter("src", "line")
_ASSISTANT = frozenset(("assistant_text", "thinking", "tool_call"))


def windows(events: list[dict], meta_events: list[dict]) -> list[tuple[dict, dict]]:
    """(anchor, end) per reply window: a prompt, a steer's delivery or a TurnBegin's user message."""
    merged = sorted(meta_events + events, key=_FILE_LINE)  # a glued TurnEnd goes before its line's TurnBegin
    out: list[tuple[dict, dict]] = []
    for _src, records in groupby(merged, _SRC):
        _file_windows(records, out)
    return out


def _file_windows(records, out: list) -> None:
    anchor, first, steers = None, None, []
    for r in records:
        kind = r["type"]
        if kind == "user_message":
            if not r.get("delivery"):
                anchor, first = r, None
            elif r["detail"] in steers:  # first in, first out
                del steers[:steers.index(r["detail"]) + 1]
                anchor, first = r, None
        elif kind == "steer_input":
            if "origin" in r:
                steers.append(r["detail"])
        elif anchor is None:
            continue
        elif kind in _ASSISTANT:
            if "origin" in anchor:  # kimi-code's messages alone carry origin
                out.append((anchor, r))
                anchor = None
            elif first is None:
                first = r
        elif "origin" in anchor:
            continue
        elif kind == "turn_end":
            anchor = None
        elif kind == "status_update" and _is_request(r):
            out.append((anchor, first or r))
            anchor = None
