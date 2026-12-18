"""parse_session's prompt gate, and the context-growth turns its prompts split."""
import re

INTERRUPT_MARKER = "[Request interrupted by user"
MESSAGE_TYPES = frozenset({"user", "assistant"})
_WS_CLASS_BODY = (
    r"\x09-\x0d\x1c-\x1f\x20\x85\xa0\u1680"
    r"\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
)
_LEADING_WS_RE = re.compile(rf"^[{_WS_CLASS_BODY}]+")
_DATA_TAG_RE = re.compile(rf"<([A-Za-z][A-Za-z0-9._:-]*)(?:[{_WS_CLASS_BODY}][^<>]*)?>")
_HUMAN_TAGS = frozenset({"pasted_content"})


def is_prompt_text(text: object) -> bool:
    # A leading tag but <pasted_content> marks injected data.
    if not isinstance(text, str):
        return False
    if text[:1].isalnum():
        return True
    if not text.strip() or text.lstrip().startswith(INTERRUPT_MARKER):
        return False
    tag = _DATA_TAG_RE.match(_LEADING_WS_RE.sub("", text))
    return tag is None or tag.group(1) in _HUMAN_TAGS


def is_prompt_record(obj: dict) -> bool:
    # Same rule: parse_session._parse_user_content.
    msg = obj.get("message")
    if obj.get("type") not in MESSAGE_TYPES or not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, str):
        return is_prompt_text(content)
    for block in content if isinstance(content, list) else ():
        btype = block.get("type") if isinstance(block, dict) else None
        if btype == "image" or (btype == "text" and is_prompt_text(block.get("text"))):
            return True
    return False


def prompt_lines(events: list[dict], meta_events: list[dict]) -> list[int]:
    """Prompt lines: flagged user_messages and `prompt` meta events."""
    return ([e["line"] for e in events if e["type"] == "user_message" and e.get("prompt")]
            + [m["line"] for m in meta_events if m["type"] == "prompt"])


def ctx_turn_records(usage_records: list[dict], boundary_lines: list[int]) -> list[dict]:
    """Each turn's last usage record in line order; zero-input turns dropped."""
    boundaries = sorted(boundary_lines)
    turns: list[dict] = []
    last: dict | None = None
    bi = 0
    for rec in sorted(usage_records, key=lambda r: r["line"]):
        while bi < len(boundaries) and boundaries[bi] <= rec["line"]:
            if last is not None:
                turns.append(last)
                last = None
            bi += 1
        last = rec
    if last is not None:
        turns.append(last)
    return [t for t in turns if t["input"] > 0]
