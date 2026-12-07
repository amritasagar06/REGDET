"""Compare two saved prediction files.  Exit codes: 0 PASS/WARNING, 1 FAILED, 2 pairing error, 3 INCONCLUSIVE."""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
import argparse
import sys

from regdet.evaluation.regression import (PairingError, PredictionSet, RegressionConfig,
                                          Status, compare)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out")
    ap.add_argument("--warn-delta", type=float, default=0.01)
    ap.add_argument("--fail-delta", type=float, default=0.03)
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = RegressionConfig(warn_delta=a.warn_delta, fail_delta=a.fail_delta,
                           n_bootstrap=a.n_bootstrap, seed=a.seed)
    base, cand = PredictionSet.load(a.baseline), PredictionSet.load(a.candidate)
    try:
        res = compare(base, cand, cfg)
    except PairingError as e:
        print(f"PAIRING ERROR: {e}", file=sys.stderr)
        return 2
    out = a.out or f"reports/regression_{base.run_id}_vs_{cand.run_id}.json"
    res.save(out)
    print(res.explain())
    print(f"\nReport saved: {out}")
    return {Status.FAILED: 1, Status.INCONCLUSIVE: 3}.get(res.status, 0)


if __name__ == "__main__":
    sys.exit(main())
