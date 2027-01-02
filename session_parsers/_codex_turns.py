"""parse_codex turns: per file in line order, each task_started opens one, closed by the next end, start or the file's end."""
import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable

KINDS = frozenset(("turn_start", "turn_end", "turn_abort"))
ORPHAN = "started before this file"
_OUTPUT = frozenset(("reasoning_raw", "tool_call", "assistant", "thinking"))


def _file(ev: dict) -> str:
    return ev.get("path") or ev["src"]


def delimit(events: list[dict]) -> list[dict]:
    """Rows in event order: a turn per task_started, numbered, `end` None while open; an end no turn awaits has no `start`."""
    per_file: dict[str, list[tuple[int, int, dict]]] = {}
    for order, ev in enumerate([ev for ev in events if ev["kind"] in KINDS]):
        per_file.setdefault(_file(ev), []).append((ev["line"], order, ev))
    rows = []
    for marks in per_file.values():
        marks.sort(key=lambda mark: mark[0])
        turn = None
        for line, order, ev in marks:
            if ev["kind"] == "turn_start":
                turn = {"order": order, "start": ev, "end": None, "stop": None}
                rows.append(turn)
            elif turn is not None:
                turn["end"], turn["stop"] = ev, line
                turn = None
            else:
                rows.append({"order": order, "start": None, "end": ev, "stop": None})
    rows.sort(key=lambda row: row["order"])
    number = 0
    for row in rows:
        number += row["start"] is not None
        row["number"] = number if row["start"] is not None else None
    return rows


def state(row: dict) -> str:
    if row["start"] is None:
        return ORPHAN
    if row["end"] is None:
        return "open"
    if row["end"]["kind"] == "turn_abort":
        return "aborted"
    return "failed" if row["end"].get("error") else "complete"


def error_of(payload: dict) -> dict | None:
    error = payload.get("error")
    return error if isinstance(error, dict) else None


def error_code(ev: dict) -> str:
    """An ended turn's codex_error_info: a name, or as JSON an object that adds data to the name."""
    info = ev["error"].get("codex_error_info")
    return info if isinstance(info, str) else json.dumps(info) if info else "-"


def outcome(row: dict) -> str:
    """The state, with the reason of a turn that did not complete."""
    name = state(row)
    if name == "failed":
        return f"FAILED({error_code(row['end'])})"
    return f"ABORTED({row['end'].get('reason')})" if name == "aborted" else name


def tally(rows: list[dict]) -> str:
    states = Counter(state(row) for row in rows)
    return f"{states['complete']} completed, {states['failed']} failed, {states['aborted']} aborted, {states['open']} open"


def locator(rows: list[dict]) -> Callable[[dict], dict | None]:
    """The turn holding an event or request record, by its file and line, else None."""
    turns: dict[str, list[dict]] = {}
    for row in rows:
        if row["start"] is not None:
            turns.setdefault(_file(row["start"]), []).append(row)
    starts = {}
    for key, held in turns.items():
        held.sort(key=lambda row: row["start"]["line"])
        starts[key] = [row["start"]["line"] for row in held]

    def turn_of(item: dict) -> dict | None:
        key = _file(item)
        index = bisect_right(starts.get(key, ()), item["line"]) - 1
        if index < 0:
            return None
        row = turns[key][index]
        return row if row["stop"] is None or item["line"] < row["stop"] else None
    return turn_of


def _item(ev: dict) -> dict:
    item = ev["payload"].get("item") if ev.get("ptype") == "item_completed" else None
    return item if isinstance(item, dict) else {}


def _model_output(ev: dict) -> bool:
    kind = ev["kind"]
    if kind in _OUTPUT or kind == "websearch" and ev.get("native"):
        return True
    return ev.get("ptype") == "local_shell_call" and ev.get("rtype") == "response_item" or \
        _item(ev).get("type") in ("Reasoning", "AgentMessage")


def _prompt(ev: dict) -> str | None:
    if ev["kind"] == "user":
        return ev.get("text")
    item = _item(ev)
    if item.get("type") != "UserMessage" or not isinstance(item.get("content"), list):
        return None
    return "\n".join(str(part.get("text") or "") for part in item["content"] if isinstance(part, dict))


def reply_latencies(events: list[dict], rows: list[dict], requests: list[dict],
                    counted: set[int]) -> list[tuple[float, dict]]:
    """claudit's one gap per turn, booked on its first billed request but a compaction's (every file's copy in `requests`, the
    `counted` ids once): its task_started to its first model output before that request, else to the request."""
    turn_of = locator(rows)
    for rec in requests:
        turn = turn_of(rec)
        if turn is not None and not rec.get("compaction") and ("request" not in turn or rec["line"] < turn["request"]["line"]):
            turn["request"] = rec
    for ev in events:
        turn = turn_of(ev)
        if turn is None:
            continue
        if (text := _prompt(ev)) is not None:
            turn.setdefault("prompt", text)
        elif ev["ts"] and "request" in turn and ev["line"] < turn["request"]["line"] and _model_output(ev):
            if "output" not in turn or ev["line"] < turn["output"]["line"]:
                turn["output"] = ev
    out = []
    for turn in rows:
        if "request" not in turn or id(turn["request"]) not in counted:
            continue
        start, end = turn["start"]["ts"], (turn.get("output") or turn["request"])["ts"]
        if start and end and end >= start:
            out.append(((end - start).total_seconds(), turn))
    return out
