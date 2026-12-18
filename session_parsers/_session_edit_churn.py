"""parse_session's per-Edit line count: the result's patch, else the call's own arguments."""
import difflib


def replace_churn(old: str, new: str) -> tuple[int, int]:
    """(added, removed) for one replaced occurrence, a port of claudit's `replace_churn`."""
    if not old:
        return (new.count("\n") + (0 if new.endswith("\n") else 1) if new else 0), 0
    # The match's last line continues after both payloads: the shared sentinel makes a payload ending mid-line change it.
    a, b = (old + "\0").split("\n"), (new + "\0").split("\n")
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += i2 - i1
            added += j2 - j1
    return added, removed


def edit_lines(tool_input: dict, structured_patch: list) -> tuple[int, int]:
    """(added, removed) lines of an Edit that succeeded: from `structured_patch` when it has one."""
    if not structured_patch:
        return replace_churn(str(tool_input.get("old_string") or ""), str(tool_input.get("new_string") or ""))
    signs = [line[0] for hunk in structured_patch for line in hunk.get("lines") or [] if line]
    return signs.count("+"), signs.count("-")
