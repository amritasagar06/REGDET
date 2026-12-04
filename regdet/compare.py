"""The core value of the system: diffing a run against a baseline."""
from dataclasses import dataclass, field
from math import comb

from .models import CaseResult, RunRecord

# With 77 intents each class has few examples, so one flipped case moves a class by several points.
# Only classes with at least this many compared cases can trigger the per-intent warning.
MIN_CATEGORY_N = 5


@dataclass
class Comparison:
    status: str                      # "pass" | "warning" | "critical"
    reasons: list[str]
    base_rate: float
    cur_rate: float
    delta: float                     # cur - base (negative = worse)
    n_compared: int                  # cases that were valid in BOTH runs and had the same label
    per_category: dict[str, dict]    # intent -> {base, cur, delta, n}
    regressions: list[tuple[CaseResult, CaseResult]] = field(default_factory=list)   # (old, new)
    improvements: list[tuple[CaseResult, CaseResult]] = field(default_factory=list)
    p_value: float = 1.0
    latency_delta_ms: float = 0.0
    token_delta: int = 0
    excluded_errors: list[str] = field(default_factory=list)   # cases with no usable answer in either run
    label_changed: list[str] = field(default_factory=list)     # cases whose expected label changed
    only_in_one: list[str] = field(default_factory=list)       # cases present in only one run


def sign_test_p(regressions: int, improvements: int) -> float:
    """Two-sided sign test: if flips were pure luck (50/50), how likely is a split this lopsided?
    Small p (< 0.05) = probably a real change, not noise."""
    n = regressions + improvements
    if n == 0:
        return 1.0
    k = min(regressions, improvements)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


def _rate(rs: list[CaseResult]) -> float:
    return sum(r.passed for r in rs) / len(rs) if rs else 0.0


def _ids(xs: list[str], limit: int = 8) -> str:
    shown = ", ".join(xs[:limit])
    return shown + (f" (+{len(xs) - limit} more)" if len(xs) > limit else "")


def compare(cur: RunRecord, base: RunRecord, warn: float = 0.03, crit: float = 0.08) -> Comparison:
    cur_by = {r.case_id: r for r in cur.results}
    base_by = {r.case_id: r for r in base.results}
    shared = sorted(set(cur_by) & set(base_by))
    only_in_one = sorted(set(cur_by) ^ set(base_by))

    # Only compare like with like:
    #   * a case whose expected label changed is measured against a different answer key -> exclude it
    #   * a case with no usable answer (error) in either run is "not measured", not "wrong" -> exclude it
    label_changed = [i for i in shared if cur_by[i].expected_category != base_by[i].expected_category]
    excluded_errors = [i for i in shared if i not in label_changed
                       and (cur_by[i].predicted_category is None or base_by[i].predicted_category is None)]
    common = [i for i in shared if i not in label_changed and i not in excluded_errors]

    c = [cur_by[i] for i in common]
    b = [base_by[i] for i in common]

    base_rate, cur_rate = _rate(b), _rate(c)
    delta = cur_rate - base_rate
    drop = -delta

    regressions = [(base_by[i], cur_by[i]) for i in common if base_by[i].passed and not cur_by[i].passed]
    improvements = [(base_by[i], cur_by[i]) for i in common if not base_by[i].passed and cur_by[i].passed]

    per_cat, reasons = {}, []
    status = "pass"
    for cat in sorted({r.expected_category for r in b}):   # intents come from the data, not a fixed list
        bs = [r for r in b if r.expected_category == cat]
        cs = [r for r in c if r.expected_category == cat]
        per_cat[cat] = {"base": _rate(bs), "cur": _rate(cs), "delta": _rate(cs) - _rate(bs), "n": len(bs)}

    if drop > crit:
        status = "critical"
        reasons.append(f"Overall pass rate dropped {drop:.1%} (critical threshold {crit:.0%}).")
    elif drop > warn:
        status = "warning"
        reasons.append(f"Overall pass rate dropped {drop:.1%} (warning threshold {warn:.0%}).")
    eligible = {k: v for k, v in per_cat.items() if v["n"] >= MIN_CATEGORY_N}
    if status == "pass" and eligible:
        worst = min(eligible.items(), key=lambda kv: kv[1]["delta"])
        if -worst[1]["delta"] > crit:
            status = "warning"
            reasons.append(f"Intent '{worst[0]}' accuracy dropped {-worst[1]['delta']:.1%} "
                           f"(on {worst[1]['n']} cases).")

    if not common:
        if status == "pass":
            status = "warning"
        reasons.append("No cases could be compared with the baseline (all were excluded or missing).")

    # Transparency about what was NOT compared (never silently ignore cases).
    if label_changed:
        if status == "pass":
            status = "warning"
        reasons.append(f"{len(label_changed)} case(s) excluded because their expected label changed since the "
                       f"baseline: {_ids(label_changed)}. Re-create the baseline.")
    if excluded_errors:
        reasons.append(f"{len(excluded_errors)} case(s) excluded because the AI gave no usable answer "
                       f"in one of the runs: {_ids(excluded_errors)}.")
    if only_in_one:
        reasons.append(f"{len(only_in_one)} case(s) exist in only one of the two runs: {_ids(only_in_one)}.")
    if cur.model != base.model:
        reasons.append(f"Model differs from the baseline ({base.model} vs {cur.model}): "
                       f"this compares models, not only prompts.")
    if not reasons and regressions:
        reasons.append(f"{len(regressions)} case(s) regressed but within tolerance.")

    return Comparison(
        status=status, reasons=reasons, base_rate=base_rate, cur_rate=cur_rate, delta=delta,
        n_compared=len(common), per_category=per_cat, regressions=regressions,
        improvements=improvements, p_value=sign_test_p(len(regressions), len(improvements)),
        latency_delta_ms=cur.avg_latency_ms - base.avg_latency_ms,
        token_delta=cur.total_tokens - base.total_tokens,
        excluded_errors=excluded_errors, label_changed=label_changed, only_in_one=only_in_one,
    )


def check_drift(rates: list[float], window: int = 7, floor: float = 0.85) -> dict:
    """Slow-drift detector: moving average of the last `window` pass rates vs a floor.
    Catches gradual decay that no single run's diff would flag."""
    if len(rates) < window:
        return {"warning": False, "avg": None, "window": window, "floor": floor, "enough_data": False}
    avg = sum(rates[-window:]) / window
    return {"warning": avg < floor, "avg": avg, "window": window, "floor": floor, "enough_data": True}


def worst_status(*statuses: str) -> str:
    order = {"pass": 0, "warning": 1, "critical": 2}
    return max(statuses, key=lambda s: order[s])