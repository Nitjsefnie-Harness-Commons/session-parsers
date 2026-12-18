"""parse_wire turns, per file in line order."""
from collections.abc import Iterable
from itertools import groupby
from operator import itemgetter

_SRC, _FILE_LINE = itemgetter("src"), itemgetter("src", "line")


def is_request(meta: dict) -> bool:
    """A billed request: a status update whose token_usage is a non-empty dict."""
    usage = meta.get("token_usage")
    return meta["type"] == "status_update" and isinstance(usage, dict) and bool(usage)


def request_input(usage: dict) -> int:
    return (usage.get("input_other") or 0) + (usage.get("input_cache_read") or 0) + (usage.get("input_cache_creation") or 0)


def delimit(meta_events: list[dict]) -> list[tuple[dict, dict | None, int, dict | None]]:
    """(turn_begin, turn_end or None, steps, last request's token_usage or None) per turn."""
    files = groupby(meta_events, _SRC)
    per_file: Iterable[Iterable[dict]]
    if next(files, None) is None or next(files, None) is None:
        per_file = [meta_events]
    else:  # a directory's files arrive merged by time
        per_file = (marks for _src, marks in groupby(sorted(meta_events, key=_FILE_LINE), _SRC))
    turns: list[tuple[dict, dict | None, int, dict | None]] = []
    for marks in per_file:
        _file_turns(marks, turns)
    return turns


def _file_turns(marks: Iterable[dict], turns: list) -> None:
    begin, steps, usage = None, 0, None
    for m in marks:
        kind = m["type"]
        if kind == "turn_begin":
            if begin is not None:
                turns.append((begin, None, steps, usage))
            begin, steps, usage = m, 0, None
        elif begin is None:
            continue
        elif kind == "turn_end":
            turns.append((begin, m, steps, usage))
            begin = None
        elif kind == "step_begin":
            steps += 1
        elif kind == "status_update" and is_request(m):
            usage = m["token_usage"]
    if begin is not None:
        turns.append((begin, None, steps, usage))


def billed(turn: tuple) -> bool:
    return turn[3] is not None and request_input(turn[3]) > 0
