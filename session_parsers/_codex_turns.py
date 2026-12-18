"""parse_codex turns: per file in line order, each task_started opens one, closed by the next end, start or the file's end."""
KINDS = frozenset(("turn_start", "turn_end", "turn_abort"))
ORPHAN = "started before this file"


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
    return "complete" if row["end"]["kind"] == "turn_end" else "aborted"
