"""parse_wire --cache rates: claudit's Kimi ladder over `_session_pricing`."""
import importlib
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

MODEL_CUTOFF = datetime.fromtimestamp(1781217035, tz=timezone.utc)
K3_CUTOFF = datetime.fromtimestamp(1784213155, tz=timezone.utc)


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


def canonical_model(wire_model: str | None, ts: datetime | None) -> str:
    """Pricing label of one record."""
    wire = wire_model or ""
    if wire.rsplit("/", 1)[-1] == "k3" or "kimi-k3" in wire:
        return "kimi-k3"
    if "kimi-k2-7-code" in wire or ts is None:
        return "kimi-k2-7-code"
    if ts < MODEL_CUTOFF:
        return "kimi-k2-6"
    return "kimi-k2-7-code" if wire or ts < K3_CUTOFF else "kimi-k3"


def request_rates(wire_model: str | None, ts: datetime | None) -> tuple[str, dict[str, float]]:
    """Label and `--rates` keys; Kimi cache writes bill at `create_1h`."""
    label = canonical_model(wire_model, ts)
    rates, _ = _resolver.resolve(label, ts, None)
    return label, {"fresh": rates["fresh"], "cache_read": rates["read"],
                   "cache_create": rates["create_1h"], "output": rates["output"]}
