"""parse_codex request records: each file's counter differenced, each request counted once across files."""
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime, timezone
from operator import itemgetter

USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
              "output_tokens", "reasoning_output_tokens", "total_tokens")
_STAMPED = frozenset(("token", "usage_record", "compaction", "compact", "model", "meta", "websearch"))
_BILLED = frozenset(("token", "compaction", "websearch"))
_NO_TIME = datetime.min.replace(tzinfo=timezone.utc)


def source_key(ev: dict) -> str:
    return ev.get("path") or ev["src"]


def backfill_models(events: list[dict]) -> int:
    """Give model-less events their file's first model by LINE; stamp each token's `thread`, `tier` and fork `replayed`.

    A usage record right before a `compacted` line becomes a `compaction`, stamped as a token: no token_count reports it."""
    declared, thread, first_meta, native = {}, {}, {}, set()
    unattributed, tokens, search_ends, usages, compacted = [], [], [], [], set()
    tiers = defaultdict(list)  # file -> (line, service tier) per settings record
    for ev in events:
        kind = ev["kind"]
        if ev.get("model") is None:
            unattributed.append(ev)
        if kind not in _STAMPED:
            continue
        if kind == "token":
            tokens.append(ev)
        elif kind == "model":
            if ev.get("model_name"):
                key = source_key(ev)
                if key not in declared or ev["line"] < declared[key][0]:
                    declared[key] = (ev["line"], ev["model_name"])
            if "service_tier" in ev:
                tiers[source_key(ev)].append((ev["line"], ev["service_tier"]))
        elif kind == "meta":
            key = source_key(ev)
            if key not in first_meta or ev["line"] < first_meta[key][0]:
                first_meta[key] = (ev["line"], bool(ev.get("forked_from")))
            if ev.get("session_id") and (key not in thread or ev["line"] < thread[key][0]):
                thread[key] = (ev["line"], str(ev["session_id"]))
        elif kind == "websearch":
            if ev.get("native"):
                native.add(source_key(ev))
            else:
                search_ends.append(ev)
        elif kind == "compact":
            compacted.add((source_key(ev), ev["line"]))
        else:
            usages.append(ev)
    filled = 0
    for ev in unattributed:
        if first := declared.get(source_key(ev)):
            ev["model"] = first[1]
            ev["model_backfilled"] = True
            filled += 1
    for settings in tiers.values():
        settings.sort(key=itemgetter(0))
    for ev in usages:
        if (source_key(ev), ev["line"] + 1) in compacted:
            ev["kind"] = "compaction"
            tokens.append(ev)
    for ev in tokens:
        key = source_key(ev)
        before = bisect_left(tiers[key], ev["line"], key=itemgetter(0)) if key in tiers else 0
        ev["tier"] = tiers[key][before - 1][1] if before else None
        ev["thread"] = thread[key][1] if key in thread else None
        forked = key in first_meta and first_meta[key][1]
        ev["replayed"] = bool(forked and key in declared and ev["line"] < declared[key][0])
    for ev in search_ends:
        ev["superseded"] = source_key(ev) in native
    return filled


def carry_models(events: list[dict]) -> None:
    """Give each event again its file's last declared model, as the loader did before a wrong one was repaired."""
    current: dict[str, str] = {}
    for ev in sorted(events, key=lambda e: e["line"]):
        key = source_key(ev)
        if ev["kind"] == "model" and ev.get("model_name"):
            current[key] = ev["model_name"]
        ev["model"] = current.get(key)
    backfill_models(events)


def file_requests(events: list[dict]) -> list[list[dict]]:
    """Each file's billed requests in line order; `advances` False only books pending `search_events` on `booked_on`."""
    per_file = defaultdict(list)
    for ev in events:
        kind = ev["kind"]
        if kind in _BILLED and (kind != "websearch" or ev.get("native")):
            per_file[source_key(ev)].append(ev)

    files = []
    for evs in per_file.values():
        evs.sort(key=lambda e: e["line"])
        prev, pending, booked, out = None, [], None, []
        for ev in evs:
            if ev["kind"] == "websearch":
                pending.append(ev)
                continue
            if ev["kind"] == "compaction":
                usage = {k: ev["last"].get(k, 0) for k in USAGE_KEYS}
                if any(usage[k] > 0 for k in USAGE_KEYS):
                    booked = {k: ev.get(k) for k in ("src", "path", "line", "ts", "model", "tier", "thread", "replayed", "response_id")}
                    booked |= {"usage": usage, "cumulative": {}, "rate_limits": {}, "advances": True, "searches": 0,
                               "search_events": [], "booked_on": None, "compaction": True}
                    out.append(booked)
                continue
            total = ev.get("total") or {}
            if not total:
                continue
            if prev is None:
                # Inherited baseline: the first snapshot less the request that produced it.
                last = ev.get("last") or {}
                prev = {k: total.get(k, 0) - last.get(k, 0) for k in USAGE_KEYS}
            delta = {k: total.get(k, 0) - prev.get(k, 0) for k in USAGE_KEYS}
            prev = {k: total.get(k, 0) for k in USAGE_KEYS}
            advances = any(delta[k] > 0 for k in USAGE_KEYS)
            if not advances and not pending:
                continue
            rec = {"src": ev["src"], "path": ev.get("path"), "line": ev["line"], "ts": ev["ts"],
                   "model": ev.get("model"), "tier": ev.get("tier"), "usage": delta, "cumulative": total,
                   "rate_limits": ev.get("rate_limits") or {}, "advances": advances, "searches": len(pending),
                   "search_events": pending, "booked_on": None if advances else booked, "thread": ev.get("thread"),
                   "replayed": ev.get("replayed", False)}
            out.append(rec)
            pending = []
            if advances:
                booked = rec
        files.append(out)
    return files


def request_usage(events: list[dict]) -> list[dict]:
    """Billed requests, each once across files, in time order."""
    files = file_requests(events)
    out = [rec for recs in files for rec in recs]
    if len(files) > 1:
        out = count_once(out)
    out.sort(key=lambda r: (r["ts"] or _NO_TIME, r["src"], r["line"]))
    return out


def count_once(records: list[dict]) -> list[dict]:
    """claudit's winner per (thread, total_tokens, n-th in file), a compaction's (thread, response id), or (file, line):
    unreplayed, attributed, path, line."""
    nth: dict[tuple, int] = defaultdict(int)
    best: dict[tuple, tuple] = {}
    for rec in records:
        key = source_key(rec)
        if rec.get("compaction"):
            ident = (rec["thread"], rec["response_id"]) if rec["thread"] and rec["response_id"] else (key, rec["line"])
        elif rec["thread"]:
            ident = (rec["thread"], rec["cumulative"].get("total_tokens", 0), rec["advances"])
            copy = (key, *ident)
            nth[copy] += 1
            ident += (nth[copy],)
        else:
            ident = (key, rec["line"])
        rank = (rec["replayed"], rec["model"] is None, key, rec["line"])
        if ident not in best or rank < best[ident][0]:
            best[ident] = (rank, rec)
    return [rec for _, rec in best.values()]
