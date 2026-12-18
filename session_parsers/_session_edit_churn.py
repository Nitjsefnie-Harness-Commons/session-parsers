"""parse_session's per-Edit line count."""
import difflib


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def replace_churn(old: str, new: str) -> tuple[int, int]:
    if not old:
        return _line_count(new), 0
    # claudit's replace_churn; the sentinel makes a mid-line ending change that line
    a, b = (old + "\0").split("\n"), (new + "\0").split("\n")
    added = removed = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            removed += i2 - i1
            added += j2 - j1
    return added, removed


def edit_lines(tool_input: dict, structured_patch: list) -> tuple[int, int]:
    if not structured_patch:
        return replace_churn(str(tool_input.get("old_string") or ""), str(tool_input.get("new_string") or ""))
    signs = [line[0] for hunk in structured_patch for line in hunk.get("lines") or [] if line]
    return signs.count("+"), signs.count("-")
