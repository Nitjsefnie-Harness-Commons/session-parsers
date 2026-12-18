"""parse_session's --api-errors: both API-error record shapes, each with claudit's error kind."""
import json
from typing import Callable, NamedTuple

ASSISTANT, SYSTEM, UNKNOWN = "assistant", "system", "unknown"
MARKER = "api_error_message"
TRANSIENT_RATE_LIMIT_MARKERS = (
    "server is temporarily limiting requests",
    "request rejected (429)",
    "currently unavailable",
)
_LOST = ("connection lost mid-response", "connection closed mid-response", "the response stopped arriving",
         "server error mid-response")
PRESENT = object()


class Status(NamedTuple):
    lo: int
    hi: int

    def matches(self, value: object) -> bool:
        # A string of ASCII digits counts; the length cap keeps int() off huge inputs.
        if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) < 10:
            value = int(value)
        return isinstance(value, int) and not isinstance(value, bool) and self.lo <= value <= self.hi


class KindRow(NamedTuple):
    kind: str
    shape: str
    fields: dict[str, object]  # None: absent or null; PRESENT: any non-null value
    text: tuple[str, ...] = ()  # any of these in the lower-cased text; () lets the fields decide


KINDS = (
    # rate_limit first: no later row may name an account-cap record.
    KindRow("rate_limit_transient", ASSISTANT, {"error": "rate_limit"}, TRANSIENT_RATE_LIMIT_MARKERS),
    KindRow("rate_limit", ASSISTANT, {"error": "rate_limit"}),
    KindRow("connection_lost", ASSISTANT, {"apiError": "connection_failed"}),
    KindRow("connection_lost", ASSISTANT, {"error": "server_error", "apiError": None}, _LOST),
    KindRow("prompt_too_long", ASSISTANT, {"apiError": "prompt_too_long"}),
    KindRow("prompt_too_long", ASSISTANT, {"error": "invalid_request", "apiError": None}, ("prompt is too long",)),
    KindRow("account_mismatch", ASSISTANT, {"apiError": "stored_login_refused"}),
    KindRow("safeguard", ASSISTANT, {"error": "invalid_request", "refusingModel": PRESENT}),
    KindRow("safeguard", ASSISTANT, {"error": "invalid_request", "apiError": None}, ("safeguards flagged",)),
    KindRow("connection_error", SYSTEM, {"status": None, "message": "Connection error."}),
    KindRow("rate_limit_transient", SYSTEM, {"status": Status(429, 429)}),
    KindRow("overloaded", ASSISTANT, {"apiErrorStatus": Status(529, 529)}),
    KindRow("overloaded", SYSTEM, {"status": Status(529, 529)}),
    # After the overloaded rows, so 529 is overloaded.
    KindRow("server_error", ASSISTANT, {"apiErrorStatus": Status(500, 599)}),
    KindRow("server_error", SYSTEM, {"status": Status(500, 599)}),
    KindRow("auth", ASSISTANT, {"error": "authentication_failed"}),
    KindRow("auth", SYSTEM, {"status": Status(401, 401)}),
    KindRow("org_access_disabled", ASSISTANT, {"error": "oauth_org_not_allowed"}),
    KindRow("malformed_response", ASSISTANT, {"error": "unknown", "apiErrorStatus": None, "apiError": None},
            ("empty or malformed response",)),
    KindRow("max_output_tokens", ASSISTANT, {"apiError": "max_output_tokens"}),
    KindRow("connection_error", ASSISTANT, {"error": "server_error", "apiErrorStatus": None, "apiError": None},
            ("reach the api server",)),
)
_BY_SHAPE = {shape: tuple(r for r in KINDS if r.shape == shape) for shape in (ASSISTANT, SYSTEM)}


def _as_dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def marker(obj: dict, line_num: int, ts: str) -> dict:
    """The meta event of an assistant record with isApiErrorMessage: its `error` names the failure."""
    return {"line": line_num, "type": MARKER, "ts": ts, "error": obj.get("error"), "raw": obj}


def is_account_cap(text: str) -> bool:
    """An error=rate_limit record's text is an account cap, not a transient 429."""
    low = text.lower()
    return not any(m in low for m in TRANSIENT_RATE_LIMIT_MARKERS)


def assistant_text(obj: dict) -> str:
    content = _as_dict(obj.get("message")).get("content") or []
    blocks = content if isinstance(content, list) else []
    return " ".join(str(c.get("text", "")) for c in blocks if isinstance(c, dict) and c.get("type") == "text")


def _fields_match(row: KindRow, src: dict) -> bool:
    for name, want in row.fields.items():
        got = src.get(name)
        if want is PRESENT:
            ok = got is not None
        elif want is None:
            ok = got is None
        elif isinstance(want, Status):
            ok = want.matches(got)
        else:
            ok = got == want
        if not ok:
            return False
    return True


def error_kind(shape: str, src: dict, text: object) -> str:
    """The first KINDS entry of `shape` that `src` (the record, or a system record's error) and `text` match."""
    low = text.lower() if isinstance(text, str) else ""
    for row in _BY_SHAPE[shape]:
        if _fields_match(row, src) and (not row.text or any(t in low for t in row.text)):
            return row.kind
    return UNKNOWN


def _shown(value: object) -> str:
    if value is None:
        return "?"
    return value if isinstance(value, str) else json.dumps(value, default=str)


def _system_row(m: dict, stamp: str) -> tuple[str, str]:
    raw = m["raw"]
    err = _as_dict(raw.get("error"))
    inner = _as_dict(err.get("error"))
    answer = _as_dict(inner.get("error"))
    text = err.get("message")
    if text is None:
        text = answer.get("message")
    err_type = answer.get("type") or inner.get("type") or err.get("type") or "?"
    head = (f"L{m['line']:<4} [{stamp}] {SYSTEM}     kind={error_kind(SYSTEM, err, text)}  "
            f"status={err.get('status', '?')}  type={err_type}  "
            f"attempt={raw.get('retryAttempt')}/{raw.get('maxRetries')}")
    retry_ms = raw.get("retryInMs")
    if isinstance(retry_ms, (int, float)):
        head += f"  retryIn={retry_ms:.0f}ms"
    return head, text if isinstance(text, str) else ""


def report(meta_events: list[dict], short_time: Callable[[str], str]) -> str:
    """System api_error records and assistant error records, in record order, then the totals."""
    lines = ["API ERRORS", "=" * 40]
    found = hits = 0
    for m in meta_events:
        if m["type"] == SYSTEM and m.get("subtype") == "api_error":
            head, text = _system_row(m, short_time(m["ts"]))
        elif m["type"] == MARKER:
            raw = m["raw"]
            text = assistant_text(raw)
            kind = error_kind(ASSISTANT, raw, text)
            head = f"L{m['line']:<4} [{short_time(m['ts'])}] {ASSISTANT}  kind={kind}"
            if kind == UNKNOWN:
                head += "".join(f"  {k}={_shown(raw.get(k))}"
                                for k in ("error", "apiError", "apiErrorStatus", "apiErrorType"))
            if m["error"] == "rate_limit" and is_account_cap(text):
                hits += 1
        else:
            continue
        found += 1
        lines.append(head)
        if text:
            lines.append("  msg: " + text.replace("\n", " ")[:200])
    lines.append(f"Total: {found} API errors, rate-limit hits (account cap): {hits}" if found
                 else "(no api_error events)")
    return "\n".join(lines)
