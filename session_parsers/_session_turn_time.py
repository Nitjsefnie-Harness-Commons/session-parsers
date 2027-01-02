"""parse_session's turn durations."""
from datetime import datetime, timedelta
from itertools import compress, repeat
from operator import eq
from typing import Callable, Optional

_MS = timedelta(milliseconds=1)
_USER = frozenset({"user_message", "injected_user", "prompt"})


def settle(events: list[dict], meta_events: list[dict], parse_ts: Callable[[str], Optional[datetime]]) -> None:
    """Stamp its own turn's `turn_ms` on a record that runs from an earlier turn, as after background agents."""
    previous: dict = {}
    users: list[dict] | None = None
    subtypes = map(dict.get, meta_events, repeat("subtype"))
    turns = compress(meta_events, map(eq, subtypes, repeat("turn_duration")))
    for m in sorted((m for m in turns if m["type"] == "system"), key=lambda m: m["line"]):
        end, src, duration = parse_ts(m["ts"]), m.get("src"), m["raw"].get("durationMs", 0) or 0
        if end is None:
            continue
        line, written = previous.get(src, (0, None))
        previous[src] = m["line"], end
        if written is None or duration <= (end - written) / _MS:
            continue
        if users is None:
            users = [e for e in (*events, *meta_events) if e["type"] in _USER]
        own = min((e for e in users if e.get("src") == src and line < e["line"] < m["line"]), key=lambda e: e["line"], default=None)
        if own and (start := parse_ts(own["ts"])):
            m["turn_ms"] = min(duration, max(0, round((end - start) / _MS)))
