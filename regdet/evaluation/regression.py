"""Paired regression detection for REGDET (Day 6).

Compares a baseline system and a candidate system on the *same* evaluation
examples. Invalid outputs / API failures are never dropped: they count as wrong
predictions in the metrics AND are tracked separately:

- invalid_output: the model answered, unusably. A sharp rise is a regression (FAILED).
- api_error / unknown / empty_input: there is no answer to judge. Too many of these
  make the run INCONCLUSIVE.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

INVALID = "__INVALID__"
OK, INVALID_OUTPUT, API_ERROR, EMPTY_INPUT, UNKNOWN = (
    "ok", "invalid_output", "api_error", "empty_input", "unknown")
_EPS = 1e-9  # so that a rise of exactly 10 points counts as 10 points


class Status(str, Enum):
    PASS = "PASS"
    WARNING = "WARNING"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"


class PairingError(ValueError):
    """Baseline and candidate are not comparable example-for-example."""


@dataclass(frozen=True)
class RegressionConfig:
    warn_delta: float = 0.01        # macro-F1 drop that triggers WARNING
    fail_delta: float = 0.03        # macro-F1 drop that (with CI) triggers FAILED
    confidence: float = 0.95        # bootstrap CI level
    n_bootstrap: int = 2000
    seed: int = 42
    min_examples: int = 200         # below this -> INCONCLUSIVE
    max_failure_rate: float = 0.05  # provider/unknown error share above this -> INCONCLUSIVE
    # Invalid-output margins: chosen (above the 1.6-point run-to-run variation seen), not calibrated.
    warn_invalid_increase: float = 0.03
    fail_invalid_increase: float = 0.10
    per_class_drop: float = 0.15    # per-intent F1 drop worth flagging
    per_class_min_support: int = 5


@dataclass
class PredictionSet:
    """Per-example predictions of one system on one evaluation split."""
    run_id: str
    dataset_fingerprint: str
    labels: list[str]               # canonical, ordered label list
    ids: list[str]
    y_true: list[str]
    y_pred: list[str]               # INVALID when no valid label was produced
    ok: list[bool]                  # False = no valid answer (authoritative)
    status: list[str] | None = None  # why: see the constants above

    def __post_init__(self):
        n = len(self.ids)
        if not (len(self.y_true) == len(self.y_pred) == len(self.ok) == n):
            raise ValueError("ids, y_true, y_pred and ok must have equal length")
        if self.status is None:
            self.status = [OK if o else UNKNOWN for o in self.ok]
        elif len(self.status) != n:
            raise ValueError("status must have the same length as ids")

    @property
    def statuses(self) -> list[str]:
        """Status per example, kept consistent with `ok`."""
        status = self.status if self.status is not None else [UNKNOWN] * len(self.ok)
        return [OK if o else (UNKNOWN if s == OK else s) for o, s in zip(self.ok, status)]

    @property
    def failure_rate(self) -> float:
        return 1.0 - (sum(self.ok) / len(self.ok)) if self.ok else 1.0

    @property
    def answered(self) -> int:
        """Examples where the model responded, usably or not."""
        return sum(s in (OK, INVALID_OUTPUT) for s in self.statuses)

    @property
    def invalid_rate(self) -> float:
        """Invalid outputs as a share of ANSWERED examples."""
        n = self.answered
        return self.statuses.count(INVALID_OUTPUT) / n if n else 0.0

    @property
    def error_rate(self) -> float:
        """Examples with no model answer, as a share of all examples."""
        return 1.0 - self.answered / len(self.ids) if self.ids else 1.0

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "labels": self.labels,
            "records": [
                {"id": i, "y_true": t, "y_pred": None if not o else p,
                 "status": s}
                for i, t, p, o, s in zip(self.ids, self.y_true, self.y_pred, self.ok, self.statuses)
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PredictionSet":
        labelset = set(d["labels"])
        ids, yt, yp, ok, status = [], [], [], [], []
        for r in d["records"]:
            raw = r.get("status", OK)
            valid = raw == OK and r.get("y_pred") in labelset
            if valid:
                status.append(OK)
            elif raw == OK:                     # said ok, but the label is not in the taxonomy
                status.append(INVALID_OUTPUT)
            elif raw in (INVALID_OUTPUT, API_ERROR, EMPTY_INPUT):
                status.append(raw)
            else:                               # legacy "failed": cause unknown
                status.append(UNKNOWN)
            ids.append(str(r["id"]))
            yt.append(r["y_true"])
            yp.append(r["y_pred"] if valid else INVALID)
            ok.append(valid)
        return cls(d["run_id"], d["dataset_fingerprint"], list(d["labels"]), ids, yt, yp, ok, status)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PredictionSet":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class RegressionResult:
    status: Status
    reason: str
    baseline_run: str
    candidate_run: str
    dataset_fingerprint: str
    n_examples: int
    baseline_macro_f1: float
    candidate_macro_f1: float
    delta_macro_f1: float
    ci_low: float
    ci_high: float
    confidence: float
    baseline_accuracy: float
    candidate_accuracy: float
    delta_accuracy: float
    mcnemar_p: float                # supplementary paired test on correctness
    baseline_failure_rate: float
    candidate_failure_rate: float
    per_class_regressions: list[dict] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    baseline_invalid_rate: float = 0.0
    candidate_invalid_rate: float = 0.0
    baseline_error_rate: float = 0.0
    candidate_error_rate: float = 0.0

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["status"] = self.status.value
        return d

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def explain(self) -> str:
        lines = [
            f"Status: {self.status.value}",
            f"Reason: {self.reason}",
            f"Macro-F1: {self.baseline_macro_f1:.4f} -> {self.candidate_macro_f1:.4f} "
            f"(delta {self.delta_macro_f1:+.4f}, {self.confidence:.0%} CI "
            f"[{self.ci_low:+.4f}, {self.ci_high:+.4f}])",
            f"Accuracy: {self.baseline_accuracy:.4f} -> {self.candidate_accuracy:.4f} "
            f"(McNemar p={self.mcnemar_p:.4g})",
            f"Failure rate: baseline {self.baseline_failure_rate:.1%}, "
            f"candidate {self.candidate_failure_rate:.1%}",
            f"Invalid output (of answered): {self.baseline_invalid_rate:.1%} -> "
            f"{self.candidate_invalid_rate:.1%}; provider/unknown errors: "
            f"{self.baseline_error_rate:.1%} -> {self.candidate_error_rate:.1%}",
        ]
        if self.per_class_regressions:
            lines.append("Intents with notable F1 drop:")
            for r in self.per_class_regressions[:10]:
                lines.append(f"  {r['label']}: {r['baseline_f1']:.2f} -> "
                             f"{r['candidate_f1']:.2f} (support {r['support']})")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Metric helpers (vectorised; equal to sklearn macro-F1 with labels=all, zero_division=0)
# --------------------------------------------------------------------------- #
def _encode(ps: PredictionSet, index: dict[str, int]):
    k = len(index)
    try:
        t = np.fromiter((index[x] for x in ps.y_true), dtype=np.int64, count=len(ps.y_true))
    except KeyError as e:
        raise PairingError(f"y_true contains a label outside the taxonomy: {e}") from None
    p = np.fromiter((index.get(x, k) for x in ps.y_pred), dtype=np.int64, count=len(ps.y_pred))
    return t, p


def _f1_vector(t: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    tp = np.bincount(t[t == p], minlength=k)[:k]
    pred_c = np.bincount(p, minlength=k + 1)[:k]
    true_c = np.bincount(t, minlength=k)[:k]
    den = pred_c + true_c
    return np.divide(2.0 * tp, den, out=np.zeros(k), where=den > 0)


def validate_pairing(base: PredictionSet, cand: PredictionSet) -> None:
    if base.dataset_fingerprint != cand.dataset_fingerprint:
        raise PairingError("dataset fingerprints differ")
    if base.labels != cand.labels:
        raise PairingError("label lists differ (content or order)")
    if base.ids != cand.ids:
        raise PairingError("example IDs differ (content or order)")
    if base.y_true != cand.y_true:
        raise PairingError("ground-truth labels differ for the same IDs")
    if len(set(base.ids)) != len(base.ids):
        raise PairingError("duplicate example IDs")


# --------------------------------------------------------------------------- #
# Core comparison
# --------------------------------------------------------------------------- #
def compare(base: PredictionSet, cand: PredictionSet,
            config: RegressionConfig = RegressionConfig()) -> RegressionResult:
    validate_pairing(base, cand)
    labels = base.labels
    k, n = len(labels), len(base.ids)
    index = {l: i for i, l in enumerate(labels)}
    t, pb = _encode(base, index)
    _, pc = _encode(cand, index)

    fb, fc = _f1_vector(t, pb, k), _f1_vector(t, pc, k)
    mb, mc = float(fb.mean()), float(fc.mean())
    delta = mc - mb
    acc_b, acc_c = float((t == pb).mean()), float((t == pc).mean())

    # Paired bootstrap over examples (same resample for both systems).
    rng = np.random.default_rng(config.seed)
    boots = np.empty(config.n_bootstrap)
    for i in range(config.n_bootstrap):
        s = rng.integers(0, n, n)
        ts = t[s]
        boots[i] = _f1_vector(ts, pc[s], k).mean() - _f1_vector(ts, pb[s], k).mean()
    alpha = 1.0 - config.confidence
    lo, hi = (float(x) for x in np.quantile(boots, [alpha / 2, 1 - alpha / 2]))

    # McNemar exact test on per-example correctness (supplementary).
    b_only = int(((t == pb) & (t != pc)).sum())   # baseline right, candidate wrong
    c_only = int(((t != pb) & (t == pc)).sum())
    p_mc = float(binomtest(b_only, b_only + c_only, 0.5).pvalue) if b_only + c_only else 1.0

    # Per-intent regressions.
    support = np.bincount(t, minlength=k)
    per_class: list[dict[str, Any]] = [
        {"label": labels[i], "baseline_f1": float(fb[i]), "candidate_f1": float(fc[i]),
         "delta": float(fc[i] - fb[i]), "support": int(support[i])}
        for i in range(k)
        if support[i] >= config.per_class_min_support
        and (fb[i] - fc[i]) >= config.per_class_drop
    ]
    per_class.sort(key=lambda r: r["delta"])

    status, reason = _decide(delta, lo, hi, n, base, cand, config)
    return RegressionResult(
        status=status, reason=reason, baseline_run=base.run_id, candidate_run=cand.run_id,
        dataset_fingerprint=base.dataset_fingerprint, n_examples=n,
        baseline_macro_f1=mb, candidate_macro_f1=mc, delta_macro_f1=delta,
        ci_low=lo, ci_high=hi, confidence=config.confidence,
        baseline_accuracy=acc_b, candidate_accuracy=acc_c, delta_accuracy=acc_c - acc_b,
        mcnemar_p=p_mc, baseline_failure_rate=base.failure_rate,
        candidate_failure_rate=cand.failure_rate, per_class_regressions=per_class,
        config=config.__dict__.copy(),
        baseline_invalid_rate=base.invalid_rate, candidate_invalid_rate=cand.invalid_rate,
        baseline_error_rate=base.error_rate, candidate_error_rate=cand.error_rate,
    )


def _decide(delta, lo, hi, n, base: PredictionSet, cand: PredictionSet, cfg: RegressionConfig):
    """Rules are checked in order; the first that applies decides."""
    if n < cfg.min_examples:
        return Status.INCONCLUSIVE, f"only {n} paired examples (minimum {cfg.min_examples})"
    rise = cand.invalid_rate - base.invalid_rate
    shift = f"invalid-output rate rose from {base.invalid_rate:.1%} to {cand.invalid_rate:.1%}"
    if cand.answered >= cfg.min_examples and rise >= cfg.fail_invalid_increase - _EPS:
        return Status.FAILED, f"{shift} (limit: +{cfg.fail_invalid_increase * 100:.0f} points)"
    if max(base.error_rate, cand.error_rate) > cfg.max_failure_rate:
        return Status.INCONCLUSIVE, (
            f"provider/unknown error rate too high (baseline {base.error_rate:.1%}, candidate "
            f"{cand.error_rate:.1%}, limit {cfg.max_failure_rate:.1%}); this is not a model quality signal")
    if delta <= -cfg.fail_delta and hi < 0:
        return Status.FAILED, (
            f"macro-F1 dropped {-delta:.4f} (>= {cfg.fail_delta}) and the "
            f"{cfg.confidence:.0%} CI upper bound {hi:+.4f} is below 0")
    if delta <= -cfg.warn_delta:
        extra = "" if hi < 0 else "; CI includes 0, so the drop may be noise"
        return Status.WARNING, f"macro-F1 dropped {-delta:.4f} (>= {cfg.warn_delta}){extra}"
    if rise >= cfg.warn_invalid_increase - _EPS:
        return Status.WARNING, shift
    return Status.PASS, f"macro-F1 delta {delta:+.4f} is within tolerance (warn at -{cfg.warn_delta})"
