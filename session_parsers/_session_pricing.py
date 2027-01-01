"""parse_session and parse_codex --cache pricing: claudit 0676dceb's rate resolver over its
src/pricing.json, shipped verbatim beside this module and read on the first priced request."""
import functools
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NamedTuple

PRICING_JSON = Path(__file__).with_name("pricing.json")
RATE_FIELDS = ("fresh", "create_5m", "create_1h", "read", "output")
_FREE_RATES = dict.fromkeys(RATE_FIELDS, 0.0)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DEFAULT_KEY = "claude-opus-4-7"
# claudit's defaults for a meter band that names no factor.
_LONG_CONTEXT_THRESHOLD, _LONG_CONTEXT_INPUT_MULT, _LONG_CONTEXT_OUTPUT_MULT = 272_000, 2.0, 1.5
_VERSIONED_KEY = re.compile(r"^claude-([a-z]+)-(\d+(?:-\d+)*)$")
_SNAPSHOT_SUFFIX = re.compile(r"^-?\d{6,8}$")
_PERMASLUG_DATE = re.compile(r"-20\d{2}(\d{4})$")
_VARIANT_SUFFIX = re.compile(r":([^:]*)$")
_TIERS = ((re.compile(r"fable|mythos"), ("fable", "mythos")), (re.compile(r"opus"), ("opus",)),
          (re.compile(r"sonnet"), ("sonnet",)), (re.compile(r"haiku"), ("haiku",)))

Schedule = list[tuple[frozenset[str] | None, int | None, int | None, dict]]


class _History(NamedTuple):
    rates: dict
    windows: list[tuple[datetime, dict]]
    start: datetime | None
    schedules: dict[int, Schedule]


class _Tables(NamedTuple):
    models: dict[str, _History]
    providers: dict[str, dict[str, list]]
    vendor_bare: dict[str, str]
    vendor_prefixes: list[str]
    vendor_hosts: dict[str, str]
    meters: dict[str, list[dict]]
    service_tiers: dict[str, dict[str, float]]


def _effective(rates: dict) -> dict:
    """A cache write rate defaults to fresh."""
    out = {field: rates.get(field, rates["fresh"]) if field.startswith("create") else rates[field]
           for field in RATE_FIELDS}
    if "web_search" in rates:
        out["web_search"] = rates["web_search"]
    return out


def _schedule(windows: list[dict]) -> Schedule:
    return [(frozenset(w["days"]) if w.get("days") else None, w.get("start"), w.get("end"),
             _effective(w["rates"])) for w in windows]


def _history(points: list[tuple[datetime | None, dict, Schedule | None]]) -> _History:
    """Each entry runs until the next one's instant; None is the start of time."""
    points = sorted(points, key=lambda p: p[0] or datetime.min.replace(tzinfo=timezone.utc))
    return _History(points[-1][1], [(nxt[0], cur[1]) for cur, nxt in zip(points, points[1:]) if nxt[0]],
                    points[0][0], {i: p[2] for i, p in enumerate(points) if p[2]})


def _provider_history(rows: list) -> _History:
    """pricing-rows/3 rows [from, fresh, output, read, note?, rest?]: `from` is null or seconds after
    the previous row's first instant, or a list of them, each after the one before."""
    points: list[tuple[datetime | None, dict, Schedule | None]] = []
    previous = 0
    for row in rows:
        slot, fresh, output, read, *tail = row
        rest = tail[-1] if tail and isinstance(tail[-1], dict) else {}
        rates = _effective({**rest, "fresh": fresh, "output": output, "read": read})
        schedule = _schedule(rest["schedule"]) if "schedule" in rest else None
        if slot is None:
            points.append((None, rates, schedule))
            continue
        deltas = slot if isinstance(slot, list) else [slot]
        second = previous
        for delta in deltas:
            second += delta
            points.append((_EPOCH + timedelta(seconds=second), rates, schedule))
        previous += deltas[0]
    return _history(points)


def _instant(stamp: str | None) -> datetime | None:
    if stamp is None:
        return None
    ts = datetime.fromisoformat(stamp)
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


@functools.cache
def _tables() -> _Tables:
    doc = json.loads(PRICING_JSON.read_text(encoding="utf-8"))
    openrouter = doc["openrouter"]
    prefixes = list(openrouter["vendor"]["prefixes"])
    bare: dict[str, str] = {}
    hosts: dict[str, str] = {}
    for key, entry in openrouter["models"].items():
        if entry.get("vendor_host"):
            hosts[key] = entry["vendor_host"]
        form = next((key[len(p) + 1:] for p in sorted(prefixes, key=len, reverse=True)
                     if key.startswith(f"{p}/")), key)
        if "/" not in form:
            bare[form] = key
    meters: dict[str, list[dict]] = {}
    for group in doc["long_context_meters"]:
        for entry in group["models"]:
            key, factors = (entry, {}) if isinstance(entry, str) else next(iter(entry.items()))
            meters.setdefault(key, []).append({"threshold": group["threshold"], **factors})
    for bands in meters.values():
        bands.sort(key=lambda band: band["threshold"])
    models = {key: _history([(_instant(e.get("from")), _effective(e), None) for e in entries])
              for key, entries in doc["models"].items()}
    return _Tables(models, doc["providers"], bare, prefixes, hosts, meters, doc["service_tiers"])


@functools.cache
def _provider_row(model: str, host: str) -> _History | None:
    rows = _tables().providers.get(model, {}).get(host)
    return _provider_history(rows) if rows else None


def _normalise(model: str | None) -> str:
    """Lower case, routing before "claude" dropped, dots as dashes."""
    m = (model or "").strip().lower()
    i = m.find("claude")
    return (m[i:] if i > 0 else m).replace(".", "-")


def _is_free(model: str | None, norm: str) -> bool:
    raw = (model or "").strip().lower()
    return any(m.endswith(":free") or m.startswith(("stealth/", "local/")) for m in (norm, raw))


def _variant_folded(norm: str) -> str:
    m = _VARIANT_SUFFIX.search(norm)
    return norm if m is None or m.group(1).lower() == "free" else norm[:m.start()]


def _longest_match(norm: str, keys) -> str | None:
    """Longest key prefixing `norm` with an empty, [ or @, or snapshot-date remainder."""
    best = None
    for key in keys:
        if norm.startswith(key) and (best is None or len(key) > len(best)):
            rest = norm[len(key):]
            if rest == "" or rest[0] in "[@" or _SNAPSHOT_SUFFIX.match(rest):
                best = key
    return best


@functools.cache
def _match_key(norm: str) -> str | None:
    return _longest_match(norm, _tables().models)


@functools.cache
def _vendor_match(norm: str) -> str | None:
    tables = _tables()
    form = _longest_match(norm, tables.vendor_bare)
    return tables.vendor_bare[form] if form is not None else None


def _vendor_row(key: str) -> _History | None:
    tables = _tables()
    tracked = tables.vendor_bare.get(key)
    return _provider_row(tracked, tables.vendor_hosts[tracked]) if tracked in tables.vendor_hosts else None


def _list_rates(key: str) -> dict | None:
    row = _tables().models.get(key) or _vendor_row(key)
    return row.rates if row else None


def _in_window(row: _History, ts: datetime | None) -> dict:
    if ts is not None:
        for end, rates in row.windows:
            if ts < end:
                return rates
    return row.rates


def _scheduled(schedule: Schedule, ts: datetime) -> dict:
    """The first weekly UTC window holding `ts`, else {}."""
    ts = ts.astimezone(timezone.utc)
    day, hhmm = _DAYS[ts.weekday()], ts.hour * 100 + ts.minute
    for days, start, end, rates in schedule:
        if days is not None and day not in days:
            continue
        if start is None or end is None or (start <= hhmm < end if start < end else hhmm >= start or hhmm < end):
            return rates
    return {}


def _provider_rates(row: _History, ts: datetime | None) -> dict:
    rates = _in_window(row, ts)
    if ts is None:
        return rates
    schedule = row.schedules.get(sum(1 for end, _ in row.windows if end <= ts))
    return {**rates, **_scheduled(schedule, ts)} if schedule else rates


def _begun(row: _History | None, ts: datetime | None) -> bool:
    return row is not None and not (row.start is not None and ts is not None and ts < row.start)


def _provider_match(norm: str, provider: str, ts: datetime | None) -> _History | None:
    """A row beginning after `ts` does not exist yet."""
    tables = _tables()
    for spelling in (norm, _PERMASLUG_DATE.sub(r"-\1", norm), _variant_folded(norm)):
        row = _provider_row(tables.vendor_bare.get(spelling, spelling), provider)
        if row is not None:
            return row if _begun(row, ts) else None
    return None


@functools.cache
def _tier(families: tuple[str, ...]) -> tuple[dict | None, str | None]:
    """The list rates of a family's newest key that has rates, and that key."""
    tables = _tables()
    versions = [(tuple(int(p) for p in m.group(2).split("-")), key)
                for key in {**tables.models, **tables.vendor_bare}
                if (m := _VERSIONED_KEY.match(key)) and m.group(1) in families and _list_rates(key)]
    if not versions:
        return None, None
    key = max(versions, key=lambda v: v[0])[1]
    return _list_rates(key), key


def _unprefixed(norm: str) -> str:
    """`norm` less a vendor prefix whose remainder is a tracked model."""
    prefix, separator, bare = norm.partition("/")
    return bare if separator and prefix in _tables().vendor_prefixes and _vendor_match(bare) is not None else norm


def at_service_tier(model: str | None, rates: dict, tier: str) -> tuple[dict, bool]:
    """Token rates times the model's factor at `tier`, and False if it has none."""
    norm = _unprefixed(_normalise(model))
    factor = _tables().service_tiers.get(tier, {}).get(_match_key(norm) or _vendor_match(norm) or "")
    if factor is None:
        return rates, rates is _FREE_RATES
    return {**rates, **{field: rates[field] * factor for field in RATE_FIELDS}}, True


def resolve(model: str | None, ts: datetime | None, provider: str | None) -> tuple[dict, str | None]:
    """Rates, and the fallback key taken when no row matched: free ids, (model, provider) row,
    models-table key, first-party vendor row, the tier's newest key, then claude-opus-4-7."""
    norm = _normalise(model)
    if _is_free(model, norm):
        return _FREE_RATES, None
    tables = _tables()
    norm = _unprefixed(norm)
    row = _provider_match(norm, provider, ts) if provider else None
    if row is not None:
        return _provider_rates(row, ts), None
    key = _match_key(norm)
    if key is not None:
        return _in_window(tables.models[key], ts), None
    vkey = _vendor_match(norm)
    if vkey in tables.vendor_hosts:
        row = _provider_row(vkey, tables.vendor_hosts[vkey])
        if row is not None and _begun(row, ts):
            return _in_window(row, ts), None
    for pattern, families in _TIERS:
        if pattern.search(norm):
            rates, tier_key = _tier(families)
            if rates is not None:
                return rates, tier_key
    rates = _list_rates(_DEFAULT_KEY)
    if rates is None:
        raise ValueError(f"{PRICING_JSON.name}: no {_DEFAULT_KEY} row prices the default estimate")
    return rates, _DEFAULT_KEY


def long_context_factors(model: str | None, window: int,
                         bandless: tuple[dict, ...] = ()) -> tuple[float, ...] | None:
    """The highest exceeded band's factors; a cache component defaults to the input factor.
    `bandless` stands in for a model the meters table omits: no band, or ({},) for claudit's default one."""
    bands = _tables().meters.get(_normalise(model)) or bandless
    if not bands or window <= bands[0].get("threshold", _LONG_CONTEXT_THRESHOLD):
        return None
    band = bands[0]
    for higher in bands[1:]:
        if window <= higher["threshold"]:
            break
        band = higher
    fresh = band.get("input_mult", _LONG_CONTEXT_INPUT_MULT)
    return (fresh, band.get("create_5m_mult", fresh), band.get("create_1h_mult", fresh),
            band.get("read_mult", fresh), band.get("output_mult", _LONG_CONTEXT_OUTPUT_MULT))


def web_searches(usage: dict) -> int:
    tool_use = usage.get("server_tool_use")
    count = tool_use.get("web_search_requests") if isinstance(tool_use, dict) else None
    return count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else 0


def request_provider(provider: object) -> str | None:
    return (provider.strip() or None) if isinstance(provider, str) else None


def request_cost(model: str | None, ts: datetime | None, provider: str | None, *, fresh: int, create: int,
                 read: int, output: int, eph5: int, eph1h: int, searches: int) -> tuple[dict, str | None]:
    """USD cost by category and the fallback key; unsplit cache writes bill at 1h."""
    if ts is not None and ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    rates, fallback = resolve(model, ts, provider)
    f = long_context_factors(model, fresh + create + read) or (1.0,) * 5
    unsplit = max(0, create - eph5 - eph1h)
    return {
        "fresh": fresh * rates["fresh"] * f[0] / 1_000_000,
        "create_5m": eph5 * rates["create_5m"] * f[1] / 1_000_000,
        "create_1h": (eph1h + unsplit) * rates["create_1h"] * f[2] / 1_000_000,
        "read": read * rates["read"] * f[3] / 1_000_000,
        "output": output * rates["output"] * f[4] / 1_000_000,
        "web_search": searches * rates.get("web_search", 0.0),
    }, fallback
