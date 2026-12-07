"""Measure how the detector behaves on unchanged vs deliberately degraded candidates.

  python scripts/validate_detector.py --base reports/predictions/llm_dev.json
  python scripts/validate_detector.py --synthetic        # dry run only, not a real result
"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import argparse
import json
from pathlib import Path

from regdet.evaluation.regression import PredictionSet, RegressionConfig
from regdet.evaluation.simulation import run_scenarios, synthetic_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-bootstrap", type=int, default=500)
    ap.add_argument("--out", default="reports/detector_validation.json")
    a = ap.parse_args()
    if not a.base and not a.synthetic:
        ap.error("pass --base <predictions.json> or --synthetic")

    base = synthetic_predictions() if a.synthetic else PredictionSet.load(a.base)
    cfg = RegressionConfig(n_bootstrap=a.n_bootstrap)
    res = run_scenarios(base, cfg, a.seeds)
    payload = {"base_run": base.run_id, "synthetic": a.synthetic, "n_seeds": a.seeds,
               "config": cfg.__dict__, "scenarios": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"| Scenario | PASS | WARNING | FAILED | INCONCLUSIVE | mean dF1 |\n|---|---|---|---|---|---|")
    for name, r in res.items():
        c = r["status_counts"]
        print(f"| {name} | {c['PASS']} | {c['WARNING']} | {c['FAILED']} | {c['INCONCLUSIVE']} "
              f"| {r['mean_delta_macro_f1']:+.4f} |")
    print(f"\n({a.seeds} runs per scenario) Saved: {a.out}")


if __name__ == "__main__":
    main()
