"""Day 7: pricing, latency/token/cost summaries, cost budget, checkpoint config check."""
from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

RESPONDED = ("ok", "invalid_output")   # the provider returned a response
DEFAULT_MAX_TOKENS = 512               # assumed for legacy checkpoint records without max_tokens


@dataclass(frozen=True)
class Pricing:
    model: str
    input_usd_per_1m: float
    output_usd_per_1m: float
    as_of: str
    source: str = ""

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1_000_000 * self.input_usd_per_1m
                + completion_tokens / 1_000_000 * self.output_usd_per_1m)


def load_pricing(path: str | Path, model: str) -> Pricing | None:
    """Pricing for `model`, or None if the file or model entry is missing."""
    p = Path(path)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    entry = data.get("models", {}).get(model)
    if entry is None:
        return None
    return Pricing(model, float(entry["input_usd_per_1m"]), float(entry["output_usd_per_1m"]),
                   str(data.get("as_of", "unknown")), str(data.get("source", "")))


def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (matches numpy's default). None for empty input."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _has_usage(r: dict) -> bool:
    return r.get("prompt_tokens") is not None and r.get("completion_tokens") is not None


def record_cost(pricing: Pricing, r: dict) -> float | None:
    """Estimated cost of one record; None when the provider reported no usage."""
    if not _has_usage(r):
        return None
    return pricing.cost_usd(r["prompt_tokens"], r["completion_tokens"])


class CostBudget:
    """Stops a run once the estimated cost of NEW calls reaches max_cost_usd.

    Checked before each call, so one call can overshoot slightly. Calls without
    usage data add nothing; --limit remains the hard cap on call count.
    """

    def __init__(self, max_cost_usd: float, pricing: Pricing | None) -> None:
        if pricing is None:
            raise ValueError("a cost budget requires pricing for the model")
        self.max_cost_usd = max_cost_usd
        self.pricing = pricing
        self.spent_usd = 0.0

    def add(self, r: dict) -> None:
        c = record_cost(self.pricing, r)
        if c is not None:
            self.spent_usd += c

    def exceeded(self) -> bool:
        return self.spent_usd >= self.max_cost_usd


def config_mismatch(recs: dict[str, dict], ids: Iterable[str], done_statuses: Iterable[str],
                    current: tuple) -> set:
    """Configs found in finished checkpoint records that differ from `current`.

    current = (model, prompt_version, json_mode, max_tokens). Non-empty result means
    resuming would silently mix configurations.
    """
    done = set(done_statuses)
    found = set()
    for i in ids:
        r = recs.get(i)
        if r is not None and r["status"] in done:
            found.add((r["model"], r["prompt_version"], r.get("json_mode", True),
                       r.get("max_tokens", DEFAULT_MAX_TOKENS)))
    return found - {current}


def summarize_records(rows: list[dict], pricing: Pricing | None = None) -> dict:
    """Operational summary of LLM prediction records (one dict per example)."""
    responded = [r for r in rows if r["status"] in RESPONDED]
    lats = [r["latency_ms"] for r in responded if r.get("latency_ms") is not None]
    with_usage = [r for r in responded if _has_usage(r)]
    missing = len(responded) - len(with_usage)

    p50, p95 = percentile(lats, 50), percentile(lats, 95)
    cost = {
        "currency": "USD", "is_estimate": True, "partial": missing > 0,
        "estimated_total_usd": None, "estimated_per_100_examples_usd": None,
        "pricing": asdict(pricing) if pricing else None,
        "basis": "provider-reported tokens x configured pricing; last record per example; "
                 "calls without usage data excluded",
    }
    if pricing and with_usage:
        total = sum(c for r in with_usage if (c := record_cost(pricing, r)) is not None)
        cost["estimated_total_usd"] = round(total, 6)
        cost["estimated_per_100_examples_usd"] = round(total / len(with_usage) * 100, 6)

    return {
        "requests": {
            "total": len(rows),
            "ok": sum(r["status"] == "ok" for r in rows),
            "invalid_output": sum(r["status"] == "invalid_output" for r in rows),
            "api_error": sum(r["status"] == "api_error" for r in rows),
            "empty_input": sum(r["status"] == "empty_input" for r in rows),
            "retries": sum(max(r.get("attempts", 1) - 1, 0) for r in rows),
        },
        "latency_ms": {
            "n": len(lats),
            "mean": round(sum(lats) / len(lats), 1) if lats else None,
            "p50": None if p50 is None else round(p50, 1),
            "p95": None if p95 is None else round(p95, 1),
            "max": round(max(lats), 1) if lats else None,
            "basis": "last model call; ok and invalid_output records only",
        },
        "tokens": {
            "prompt_total": sum(r["prompt_tokens"] for r in with_usage) if with_usage else None,
            "completion_total": sum(r["completion_tokens"] for r in with_usage) if with_usage else None,
            "calls_with_usage": len(with_usage),
            "calls_missing_usage": missing,
        },
        "cost": cost,
    }