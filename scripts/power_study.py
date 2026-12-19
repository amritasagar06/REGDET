"""How sensitive is the detector, and how often does it cry wolf? Offline, no model calls.

Takes the real TF-IDF dev predictions, samples n examples, then makes a candidate by flipping a
share of correct predictions to wrong ones (plus 1% symmetric noise, so unchanged systems are not
byte-identical) and runs the real detector. The 0% row is the false-alarm rate.

  python scripts/power_study.py --trials 200      # -> reports/power_study.json, docs/power_study.png

The baseline is the TF-IDF model trained on the training split and predicting all 2,001 dev
examples (the same model as scripts/run_tfidf_baseline.py).

This describes artificial flips of TF-IDF predictions, not every real regression. Results depend
on the detector settings, which are chosen, not calibrated.
"""
import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from regdet.evaluation.regression import PredictionSet, RegressionConfig, Status, compare
from regdet.evaluation.simulation import degrade_random, symmetric_noise
from regdet.records import PredictionRecord, to_prediction_set
from regdet.systems.tfidf_baseline import TfidfBaseline
from regdet.taxonomy import Taxonomy

SIZES = (200, 385, 1000, 2001)
DROPS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.10)
NOISE = 0.01


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def tfidf_dev_predictions(data: Path = Path("data/banking77")) -> PredictionSet:
    """Train on the training split only; predict every dev example."""
    def read(name: str) -> list[dict]:
        with (data / name).open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    taxonomy = Taxonomy.from_json(data / "labels.json")
    train, dev = read("train.jsonl"), read("dev.jsonl")
    model = TfidfBaseline().fit([r["text"] for r in train], [r["label_name"] for r in train])
    rows = model.predict([r["text"] for r in dev], example_ids=[r["id"] for r in dev],
                         true_labels=[r["label_name"] for r in dev])
    return to_prediction_set("tfidf-dev-full", "dev-full", list(taxonomy.labels),
                             [PredictionRecord.from_tfidf(r) for r in rows])


def subsample(ps: PredictionSet, n: int, seed: int) -> PredictionSet:
    if n > len(ps.ids):
        raise ValueError(f"cannot sample {n} examples from {len(ps.ids)}")
    idx = sorted(np.random.default_rng(seed).choice(len(ps.ids), size=n, replace=False))
    pick = lambda xs: [xs[i] for i in idx]  # noqa: E731
    return replace(ps, ids=pick(ps.ids), y_true=pick(ps.y_true), y_pred=pick(ps.y_pred),
                   ok=pick(ps.ok), status=pick(ps.statuses))


def run(base: PredictionSet, trials: int, n_bootstrap: int) -> dict:
    results: dict = {}
    for n in SIZES:
        results[str(n)] = {}
        for drop in DROPS:
            counts = {s.value: 0 for s in Status}
            for t in range(trials):
                sample = subsample(base, n, t)
                cand = degrade_random(symmetric_noise(sample, NOISE, 10_000 + t), drop, 20_000 + t)
                cfg = RegressionConfig(n_bootstrap=n_bootstrap, seed=t)
                counts[compare(sample, cand, cfg).status.value] += 1
            flagged = counts["WARNING"] + counts["FAILED"]
            results[str(n)][f"{drop:.2f}"] = {
                "trials": trials, "status_counts": counts,
                "flagged_rate": flagged / trials, "flagged_ci": wilson(flagged, trials),
                "failed_rate": counts["FAILED"] / trials, "failed_ci": wilson(counts["FAILED"], trials)}
            print(f"n={n:<5} drop={drop:.0%}: flagged {flagged}/{trials}  FAILED {counts['FAILED']}/{trials}",
                  flush=True)
    return results


def plot(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title in ((axes[0], "flagged", "Flagged (WARNING or FAILED)"), (axes[1], "failed", "FAILED")):
        for n, rows in results.items():
            xs = [float(d) * 100 for d in rows]
            ys = [r[f"{key}_rate"] for r in rows.values()]
            lo = [r[f"{key}_rate"] - r[f"{key}_ci"][0] for r in rows.values()]
            hi = [r[f"{key}_ci"][1] - r[f"{key}_rate"] for r in rows.values()]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=f"n={n}")
        ax.set_title(title)
        ax.set_xlabel("injected accuracy drop (percentage points)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("share of trials")
    axes[0].legend(title="examples")
    fig.suptitle("Detector sensitivity on artificially degraded TF-IDF predictions (0% = false alarms)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="optional saved PredictionSet instead of the full TF-IDF dev run")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--n-bootstrap", type=int, default=500, help="detector default is 2000; 500 keeps this fast")
    ap.add_argument("--out", default="reports/power_study.json")
    ap.add_argument("--png", default="docs/power_study.png")
    a = ap.parse_args(argv)
    base = PredictionSet.load(a.base) if a.base else tfidf_dev_predictions()
    acc = sum(t == p for t, p in zip(base.y_true, base.y_pred)) / len(base.ids)
    print(f"base: {base.run_id}, {len(base.ids)} examples, accuracy {acc:.4f}")
    too_big = [n for n in SIZES if n > len(base.ids)]
    if too_big:
        print(f"base has only {len(base.ids)} examples; cannot sample {too_big}", file=sys.stderr)
        return 2
    results = run(base, a.trials, a.n_bootstrap)
    payload = {"base_run": base.run_id, "base_examples": len(base.ids), "base_accuracy": acc, "trials": a.trials, "n_bootstrap": a.n_bootstrap,
               "symmetric_noise": NOISE, "sizes": list(SIZES), "drops": list(DROPS), "results": results,
               "note": "artificial flips of TF-IDF predictions; samples are random, not stratified"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    plot(results, Path(a.png))
    print(f"saved {a.out} and {a.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
