"""parse_codex --cache rates: claudit's, from `_session_pricing`, at each request's own time and service tier."""
import importlib
import importlib.util
import re
from datetime import datetime
from pathlib import Path

RATE_KEYS = ("input", "cached", "cache_write", "output")
_SEPARATED = re.compile(r"^gpt(?=[0-9.])")
_DEFAULT_BAND: tuple[dict, ...] = ({},)


def _sibling(name: str):
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    if spec is None or spec.loader is None:
        raise ImportError(f"no {name}.py beside {__file__}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_resolver = _sibling("_session_pricing")


def model_id(model: str | None) -> str:
    return _SEPARATED.sub("gpt-", (model or "").strip().lower())


def request_rates(model: str | None, ts: datetime | None,
                  tier: str | None = None) -> tuple[dict[str, float], tuple[str, str] | None]:
    """--rates keys plus `web_search`, and for an estimate what is missing and the rate used instead."""
    rates, fallback = _resolver.resolve(model_id(model), ts, None)
    estimate = ("rate row", f"{fallback} default") if fallback else None
    if tier and tier != "default" and not fallback:
        rates, known = _resolver.at_service_tier(model_id(model), rates, tier)
        estimate = None if known else (f"factor for service tier {tier}", "standard rate")
    return {"input": rates["fresh"], "cached": rates["read"], "cache_write": rates["create_1h"],
            "output": rates["output"], "web_search": rates.get("web_search", 0.0)}, estimate


def price_request(usage: dict, rates: dict[str, float], model: str | None) -> tuple[float, int, bool]:
    """USD, fresh input and meter flag of ONE request; cached and written input are subsets of input."""
    total_in = max(0, usage.get("input_tokens", 0))
    cached = max(0, usage.get("cached_input_tokens", 0))
    written = max(0, usage.get("cache_write_input_tokens", 0))
    out = max(0, usage.get("output_tokens", 0))
    fresh = max(0, total_in - cached - written)
    factors = _resolver.long_context_factors(model_id(model), total_in, _DEFAULT_BAND)
    fresh_f, _, write_f, read_f, out_f = factors or (1.0,) * 5
    cost = (fresh * rates["input"] * fresh_f + cached * rates["cached"] * read_f
            + written * rates["cache_write"] * write_f + out * rates["output"] * out_f) / 1_000_000.0
    return cost, fresh, factors is not None
