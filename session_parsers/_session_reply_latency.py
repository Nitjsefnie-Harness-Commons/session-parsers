"""parse_session's reply latency, as claudit times it."""
from datetime import datetime
from typing import Callable, Optional

INTERRUPTED = "(interrupted)"
LINE = "assistant_line"
_ENDS = frozenset({"assistant_usage", "api_error_message", LINE})
_ITEMS = _ENDS | {"user_message", "prompt", "system"}
Pair = tuple[float, dict, str]
ParseTs = Callable[[str], Optional[datetime]]


def marker(line_num: int, ts: str) -> dict:
    return {"type": LINE, "line": line_num, "ts": ts}


def _end(out: list[Pair], anchor: tuple[dict, datetime], end: dict, label: str, parse_ts: ParseTs) -> None:
    at = parse_ts(end["ts"])
    if at is not None and at >= anchor[1]:
        out.append(((at - anchor[1]).total_seconds(), anchor[0], label))


def pairs(events: list[dict], meta_events: list[dict], parse_ts: ParseTs, interrupt: str) -> list[Pair]:
    """(seconds, user event, model or INTERRUPTED) per wait, per file in line order.

    Unreplayed user text or image restarts it; an interrupt ends it as INTERRUPTED, a
    system/api_error drops it, and the next assistant line ends it: timed when that
    line opens a request with a real model."""
    items = sorted((x for x in (*meta_events, *events) if x["type"] in _ITEMS),
                   key=lambda x: (x.get("src") or "", x["line"]))
    out: list[Pair] = []
    src, anchor, seen = None, None, {}
    for it in items:
        if it.get("src") != src:
            src, anchor, seen = it.get("src"), None, {}
        kind = it["type"]
        if kind == "system":
            if it.get("subtype") == "api_error":
                anchor = None
        elif kind in _ENDS:
            if anchor is not None and kind == "assistant_usage" and it.get("model") != "<synthetic>":
                _end(out, anchor, it, it.get("model") or "(unknown)", parse_ts)
            anchor = None
        elif kind == "user_message" or it.get("image"):
            uuid = it.get("uuid")
            text = (it.get("detail") or "").lstrip() if kind == "user_message" else "image"
            if (uuid and seen.setdefault(uuid, it["line"]) != it["line"]) or not text:
                continue
            if text.startswith(interrupt):
                if anchor is not None:
                    _end(out, anchor, it, INTERRUPTED, parse_ts)
                anchor = None
            elif (at := parse_ts(it["ts"])) is not None:
                anchor = (it, at)
    return out


def row(dur: float, ev: dict, short_time: Callable[[str], str], label: str = "") -> str:
    preview = (ev.get("detail", "") or "").replace("\n", " ").strip()
    if len(preview) > 60:
        preview = preview[:57] + "..."
    return f"  {short_time(ev['ts']):<19}  L{ev['line']:<4}  {dur:>8.2f}s  {label}{preview}"


def split(found: list[Pair], short_time: Callable[[str], str]) -> tuple[list[Pair], list[str]]:
    """Timed waits, and lines listing the interrupted ones."""
    cut = [row(d, ev, short_time, INTERRUPTED + " ") for d, ev, model in found if model == INTERRUPTED]
    timed = [p for p in found if p[2] != INTERRUPTED]
    return timed, (["", "INTERRUPTED (listed, not counted):", *cut] if cut else [])
