import json

import pytest

from regdet.ops import (
    CostBudget,
    Pricing,
    config_mismatch,
    load_pricing,
    percentile,
    summarize_records,
)

PRICING = Pricing("m", 1.0, 2.0, "2026-12-09")


def row(status="ok", lat=100.0, pt=100, ct=10, attempts=1):
    return {"status": status, "latency_ms": lat, "prompt_tokens": pt,
            "completion_tokens": ct, "attempts": attempts}


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None


def test_summary_counts_latency_tokens_cost():
    rows = [row(), row(), row("api_error", 50.0, None, None, attempts=4),
            row("invalid_output", 200.0), row("empty_input", None, None, None, attempts=0)]
    s = summarize_records(rows, PRICING)
    r = s["requests"]
    assert (r["total"], r["ok"], r["invalid_output"], r["api_error"], r["empty_input"]) == (5, 2, 1, 1, 1)
    assert r["retries"] == 3
    assert s["latency_ms"]["n"] == 3            # api_error / empty_input excluded
    assert s["latency_ms"]["p50"] == 100.0 and s["latency_ms"]["max"] == 200.0
    assert s["latency_ms"]["mean"] == pytest.approx(133.3)
    assert s["tokens"]["prompt_total"] == 300 and s["tokens"]["completion_total"] == 30
    assert s["tokens"]["calls_missing_usage"] == 0
    assert s["cost"]["estimated_total_usd"] == pytest.approx(0.00036)
    assert s["cost"]["estimated_per_100_examples_usd"] == pytest.approx(0.012)
    assert s["cost"]["partial"] is False


def test_missing_usage_not_fabricated():
    s = summarize_records([row(pt=None, ct=None)], PRICING)
    assert s["tokens"]["prompt_total"] is None
    assert s["tokens"]["calls_missing_usage"] == 1
    assert s["cost"]["estimated_total_usd"] is None and s["cost"]["partial"] is True


def test_partial_cost():
    s = summarize_records([row(), row(pt=None, ct=None)], PRICING)
    assert s["cost"]["partial"] is True
    assert s["cost"]["estimated_total_usd"] == pytest.approx(0.00012)


def test_no_pricing_and_empty_rows():
    s = summarize_records([row()], None)
    assert s["cost"]["estimated_total_usd"] is None and s["cost"]["pricing"] is None
    e = summarize_records([], PRICING)
    assert e["latency_ms"]["n"] == 0 and e["latency_ms"]["p95"] is None


def test_budget():
    b = CostBudget(0.0015, PRICING)
    b.add(row(pt=1000, ct=0))
    assert not b.exceeded()
    b.add(row(pt=1000, ct=0))
    assert b.exceeded()
    b.add(row(pt=None, ct=None))                # no usage: adds nothing
    assert b.spent_usd == pytest.approx(0.002)


def test_budget_requires_pricing():
    with pytest.raises(ValueError):
        CostBudget(1.0, None)


def test_load_pricing(tmp_path):
    p = tmp_path / "pricing.json"
    p.write_text(json.dumps({"as_of": "2026-12-09", "models": {
        "m": {"input_usd_per_1m": 0.1, "output_usd_per_1m": 0.2}}}), encoding="utf-8")
    got = load_pricing(p, "m")
    assert got.input_usd_per_1m == 0.1 and got.as_of == "2026-12-09"
    assert load_pricing(p, "other") is None
    assert load_pricing(tmp_path / "missing.json", "m") is None


def test_config_mismatch():
    recs = {
        "a": {"status": "ok", "model": "m", "prompt_version": "p1", "json_mode": True},
        "b": {"status": "api_error", "model": "x", "prompt_version": "zz"},   # not finished: ignored
        "c": {"status": "ok", "model": "m", "prompt_version": "p0"},
    }
    cur = ("m", "p1", True, 512)
    done = ("ok", "invalid_output", "empty_input")
    assert config_mismatch(recs, ["a", "b", "c"], done, cur) == {("m", "p0", True, 512)}
    assert config_mismatch(recs, ["a"], done, cur) == set()
    assert config_mismatch(recs, ["a"], done, ("m", "p1", False, 512)) == {("m", "p1", True, 512)}