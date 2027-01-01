"""parse_session --cache: tokens per model, each request priced at claudit's rates, and the subagents' share."""
from collections import defaultdict
from types import ModuleType
from typing import Callable, NamedTuple

COUNTS = ("fresh", "create", "read", "output", "turns", "eph5", "eph1h")
CATEGORIES = ("fresh", "create_5m", "create_1h", "read", "output", "web_search")


class Tally(NamedTuple):
    per_model: dict[str, dict[str, int]]
    requests: list[dict]
    costs: dict[str, float]
    fallbacks: dict[str, str]


def _numbers(usage: dict) -> dict[str, int]:
    split = usage.get("cache_creation")
    split = split if isinstance(split, dict) else {}
    return {
        "fresh": usage.get("input_tokens", 0) or 0,
        "create": usage.get("cache_creation_input_tokens", 0) or 0,
        "read": usage.get("cache_read_input_tokens", 0) or 0,
        "output": usage.get("output_tokens", 0) or 0,
        "eph5": split.get("ephemeral_5m_input_tokens", 0) or 0,
        "eph1h": split.get("ephemeral_1h_input_tokens", 0) or 0,
    }


def _calls(m: dict) -> list[tuple[str, dict[str, int]]]:
    """The model and tokens of a request, then of each advisor call its summed usage holds under another model."""
    model = m.get("model") or "(unknown)"
    own = _numbers(m["usage"])
    advised = [(call["model"], _numbers(call)) for call in m["usage"].get("iterations") or ()
               if isinstance(call, dict) and call.get("type") == "advisor_message"
               and isinstance(call.get("model"), str) and call["model"] not in ("", model)]
    for _, numbers in advised:
        own = {name: own[name] - count for name, count in numbers.items()}
    return [(model, own), *advised]


def tally(meta_events: list[dict], pricing: ModuleType, parse_timestamp: Callable) -> Tally:
    """Sum the assistant usage events; a <synthetic> stub reached no API and is left out."""
    per_model: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    requests: dict[object, dict] = {}
    for m in meta_events:
        if m["type"] != "assistant_usage" or m.get("model") == "<synthetic>":
            continue
        req_id = m.get("requestId")
        # The request's own call last: the provider and searches below are its.
        for n, (model, numbers) in reversed(list(enumerate(_calls(m)))):
            per_model[model]["turns"] += 1
            request = requests.setdefault((req_id or (m.get("src"), m["line"]), n), {
                "requestId": req_id or f"(no-req-L{m['line']})", "first_line": m["line"], "first_ts": m["ts"],
                "model": model, "provider": None, **dict.fromkeys(numbers, 0), "searches": 0})
            for name, count in numbers.items():
                per_model[model][name] += count
                request[name] += count
        request["provider"] = request["provider"] or pricing.request_provider(m.get("provider"))
        request["searches"] += pricing.web_searches(m["usage"])

    costs: dict[str, float] = dict.fromkeys(CATEGORIES, 0.0)
    fallbacks: dict[str, str] = {}
    for r in requests.values():
        # Unsplit writes are priced at the 1h rate, so the tables show them in that column.
        r["eph1h"] += max(0, r["create"] - r["eph5"] - r["eph1h"])
        priced, fallback = pricing.request_cost(
            r["model"], parse_timestamp(r["first_ts"]), r["provider"], fresh=r["fresh"], create=r["create"],
            read=r["read"], output=r["output"], eph5=r["eph5"], eph1h=r["eph1h"], searches=r["searches"])
        if fallback:
            fallbacks[r["model"]] = fallback
        r["cost"] = sum(priced.values())
        for category, cost in priced.items():
            costs[category] += cost
    return Tally(per_model, list(requests.values()), costs, fallbacks)


def total(per_model: dict[str, dict[str, int]]) -> dict[str, int]:
    return {name: sum(counts[name] for counts in per_model.values()) for name in COUNTS}


def uuids(meta_events: list[dict]) -> set[str]:
    """The record uuids behind the usage events, for a companion file that repeats some of them."""
    return {uuid for m in meta_events if m["type"] == "assistant_usage"
            for uuid in (m["uuid"], *m.get("alias_uuids", ())) if uuid}
