"""A/A check on a real LLM: compare two runs of the SAME configuration on the same examples.

  python scripts/aa_llm_noise.py --a reports/predictions/llm_dev.json --b reports/predictions/llm_dev_run2.json
Reports run-to-run disagreement and the macro-F1 delta between the runs (the noise floor).
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import argparse
import json
from dataclasses import replace
from pathlib import Path

from regdet.evaluation.regression import PredictionSet, RegressionConfig, compare


def restrict_common(a: PredictionSet, b: PredictionSet):
    """Keep only example IDs present in both runs (keeps a's order)."""
    if a.dataset_fingerprint.split("-")[0] != b.dataset_fingerprint.split("-")[0] or a.labels != b.labels:
        raise SystemExit("Runs are from different datasets/label lists; cannot compare.")
    common = [i for i in a.ids if i in set(b.ids)]
    ia = {k: n for n, k in enumerate(a.ids)}
    ib = {k: n for n, k in enumerate(b.ids)}
    fp = f"{a.dataset_fingerprint.split('-')[0]}-common{len(common)}"

    def cut(ps, idx):
        sel = [idx[i] for i in common]
        return replace(ps, dataset_fingerprint=fp, ids=common,
                       y_true=[ps.y_true[j] for j in sel],
                       y_pred=[ps.y_pred[j] for j in sel], ok=[ps.ok[j] for j in sel],
                       status=[ps.status[j] for j in sel])

    return cut(a, ia), cut(b, ib)


def valid_in_both(a: PredictionSet, b: PredictionSet):
    """Keep only examples where BOTH runs returned a usable label (isolates label noise)."""
    keep = [i for i in range(len(a.ids)) if a.ok[i] and b.ok[i]]
    fp = f"{a.dataset_fingerprint.split('-')[0]}-validboth{len(keep)}"

    def cut(ps):
        return replace(ps, dataset_fingerprint=fp, ids=[ps.ids[i] for i in keep],
                       y_true=[ps.y_true[i] for i in keep],
                       y_pred=[ps.y_pred[i] for i in keep], ok=[ps.ok[i] for i in keep],
                       status=[ps.status[i] for i in keep])

    return cut(a), cut(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default="reports/aa_llm_noise.json")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    args = ap.parse_args()

    a, b = restrict_common(PredictionSet.load(args.a), PredictionSet.load(args.b))
    n = len(a.ids)
    res = compare(a, b, RegressionConfig(n_bootstrap=args.n_bootstrap))
    same_pred = sum(x == y for x, y in zip(a.y_pred, b.y_pred))
    both_ok = [i for i in range(n) if a.ok[i] and b.ok[i]]
    same_ok = sum(a.y_pred[i] == b.y_pred[i] for i in both_ok)
    ok_flip = sum(a.ok[i] != b.ok[i] for i in range(n))
    va, vb = valid_in_both(a, b)
    res_valid = compare(va, vb, RegressionConfig(n_bootstrap=args.n_bootstrap)) if len(va.ids) else None
    out = {
        "valid_in_both_result": res_valid.to_dict() if res_valid else None,
        "run_a": a.run_id, "run_b": b.run_id, "n_examples": n,
        "identical_predictions": same_pred, "identical_rate": same_pred / n,
        "identical_rate_when_both_valid": (same_ok / len(both_ok)) if both_ok else None,
        "valid_in_one_run_only": ok_flip,
        "result": res.to_dict(),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Examples compared: {n}")
    print(f"Identical predictions: {same_pred}/{n} ({same_pred / n:.1%}); "
          f"among examples valid in both runs: {same_ok}/{len(both_ok)}")
    print(f"Valid in only one run: {ok_flip}")
    print("\n--- All examples (failures counted as wrong) ---")
    print(res.explain())
    if res_valid:
        print(f"\n--- Only examples valid in BOTH runs (n={len(va.ids)}): label noise without failure noise ---")
        print(res_valid.explain())
    print(f"\nSaved: {args.out}")
    print("Interpretation: this delta is pure run-to-run noise for an unchanged system.")


if __name__ == "__main__":
    main()