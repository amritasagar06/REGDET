"""Controlled regression scenarios used to validate the detector (Day 6)."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

import numpy as np

from .regression import PredictionSet, RegressionConfig, Status, compare


def _wrong_label(rng, labels, true):
    while True:
        l = labels[int(rng.integers(len(labels)))]
        if l != true:
            return l


def _correct_idx(ps):
    return [i for i, (t, p, o) in enumerate(zip(ps.y_true, ps.y_pred, ps.ok)) if o and t == p]


def _wrong_idx(ps):
    return [i for i, (t, p, o) in enumerate(zip(ps.y_true, ps.y_pred, ps.ok)) if o and t != p]


def _copy(ps, run_id):
    return replace(ps, run_id=run_id, y_pred=list(ps.y_pred), ok=list(ps.ok), status=list(ps.status))


def degrade_random(ps: PredictionSet, fraction: float, seed: int) -> PredictionSet:
    """Turn `fraction` of ALL examples from correct to wrong."""
    rng = np.random.default_rng(seed)
    out = _copy(ps, f"{ps.run_id}+random{fraction}")
    cand = _correct_idx(ps)
    m = min(round(fraction * len(ps.ids)), len(cand))
    for i in rng.choice(cand, size=m, replace=False):
        out.y_pred[i] = _wrong_label(rng, ps.labels, ps.y_true[i])
    return out


def degrade_intents(ps: PredictionSet, intents: list[str], flip_rate: float, seed: int) -> PredictionSet:
    """Break `flip_rate` of the correct predictions belonging to chosen intents."""
    rng = np.random.default_rng(seed)
    out = _copy(ps, f"{ps.run_id}+intents")
    target = set(intents)
    for i in _correct_idx(ps):
        if ps.y_true[i] in target and rng.random() < flip_rate:
            out.y_pred[i] = _wrong_label(rng, ps.labels, ps.y_true[i])
    return out


def symmetric_noise(ps: PredictionSet, rate: float, seed: int) -> PredictionSet:
    """Flip m correct->wrong and m wrong->correct: different predictions, ~equal quality."""
    rng = np.random.default_rng(seed)
    out = _copy(ps, f"{ps.run_id}+noise")
    good, bad = _correct_idx(ps), _wrong_idx(ps)
    m = min(round(rate * len(ps.ids)), len(good), len(bad))
    for i in rng.choice(good, size=m, replace=False):
        out.y_pred[i] = _wrong_label(rng, ps.labels, ps.y_true[i])
    for i in rng.choice(bad, size=m, replace=False):
        out.y_pred[i] = ps.y_true[i]
    return out


def default_scenarios(base: PredictionSet) -> dict[str, Callable[[int], PredictionSet]]:
    def targeted(seed):
        rng = np.random.default_rng(seed)
        intents = list(rng.choice(base.labels, size=10, replace=False))
        return degrade_intents(base, intents, 0.5, seed)

    return {
        "A/A identical": lambda s: _copy(base, f"{base.run_id}+same"),
        "A/A symmetric noise 1%": lambda s: symmetric_noise(base, 0.01, s),
        "random degrade 1%": lambda s: degrade_random(base, 0.01, s),
        "random degrade 2%": lambda s: degrade_random(base, 0.02, s),
        "random degrade 5%": lambda s: degrade_random(base, 0.05, s),
        "random degrade 10%": lambda s: degrade_random(base, 0.10, s),
        "targeted: 10 intents x 50% broken": targeted,
    }


def run_scenarios(base: PredictionSet, config: RegressionConfig, n_seeds: int = 20) -> dict:
    """Run every scenario over several seeds; report status counts and mean delta."""
    results = {}
    for name, make in default_scenarios(base).items():
        counts = {s.value: 0 for s in Status}
        deltas = []
        for seed in range(n_seeds):
            cfg = replace(config, seed=seed)
            r = compare(base, make(seed), cfg)
            counts[r.status.value] += 1
            deltas.append(r.delta_macro_f1)
        results[name] = {"n_runs": n_seeds, "status_counts": counts,
                         "mean_delta_macro_f1": float(np.mean(deltas)),
                         "min_delta_macro_f1": float(np.min(deltas))}
    return results


def synthetic_predictions(n=3080, k=77, accuracy=0.85, seed=0, run_id="synthetic-base",
                          fingerprint="synthetic") -> PredictionSet:
    """Synthetic stand-in system for tests / dry runs. NOT a real result."""
    rng = np.random.default_rng(seed)
    labels = [f"intent_{i:02d}" for i in range(k)]
    y_true = [labels[int(i)] for i in rng.integers(0, k, n)]
    y_pred = [t if rng.random() < accuracy else _wrong_label(rng, labels, t) for t in y_true]
    return PredictionSet(run_id, fingerprint, labels, [f"ex{i}" for i in range(n)],
                         y_true, y_pred, [True] * n)
