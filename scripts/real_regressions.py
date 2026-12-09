"""Real (deliberately induced) regressions, evaluated on the FULL dev set. Free, CPU only, no API.

Baseline = your saved tfidf-logreg-v1 dev predictions. Each candidate is a genuinely retrained model:
config changes, less/noisier training data, plus an unchanged retrain (control) and an optional
sentence-embedding model. Only train.jsonl is used for fitting; test.jsonl is never touched.

  python scripts/real_regressions.py
  python scripts/real_regressions.py --with-embeddings     # needs: pip install sentence-transformers
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import argparse
import json
import random
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from regdet.evaluation.regression import PredictionSet, RegressionConfig, compare

DATA = Path("data/banking77")
TFIDF_PREDS = Path("reports/tfidf_baseline_dev_predictions.jsonl")
TFIDF_REPORT = Path("reports/tfidf_baseline_dev_report.json")
OUT = Path("reports/predictions/real")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def tfidf_lr(train_x, train_y, dev_x, ngram=(1, 2), min_df=1, C=10.0):
    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=ngram, sublinear_tf=True, min_df=min_df),
        LogisticRegression(C=C, max_iter=1000, random_state=42),
    )
    pipe.fit(train_x, train_y)
    return [str(p) for p in pipe.predict(dev_x)]


def noisy_labels(y, frac, seed):
    """Shuffle the labels of `frac` of the examples among themselves (up to frac label noise)."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(y)), round(frac * len(y)))
    vals = [y[i] for i in idx]
    rng.shuffle(vals)
    y2 = list(y)
    for i, v in zip(idx, vals):
        y2[i] = v
    return y2


def embeddings_lr(train_x, train_y, dev_x):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    xt = m.encode(train_x, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    xd = m.encode(dev_x, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    clf = LogisticRegression(C=10.0, max_iter=2000, random_state=42).fit(xt, train_y)
    return [str(p) for p in clf.predict(xd)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-embeddings", action="store_true")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--out", default="reports/real_regressions.json")
    a = ap.parse_args()

    labels = [x["name"] for x in sorted(json.loads((DATA / "labels.json").read_text(encoding="utf-8")),
                                        key=lambda x: x["id"])]
    train, dev = read_jsonl(DATA / "train.jsonl"), read_jsonl(DATA / "dev.jsonl")
    tx, ty = [r["text"] for r in train], [r["label_name"] for r in train]
    dx = [r["text"] for r in dev]
    ids, y_true = [r["id"] for r in dev], [r["label_name"] for r in dev]

    fp = "unknown"
    saved_acc = None
    if TFIDF_REPORT.exists():
        rep = json.loads(TFIDF_REPORT.read_text(encoding="utf-8"))
        fp = rep.get("dev_fingerprint", fp)
        saved_acc = rep.get("metrics", {}).get("accuracy")
    set_fp = f"{fp[:16]}-fulldev{len(ids)}"

    def to_set(run_id, preds):
        return PredictionSet(run_id, set_fp, labels, ids, y_true, preds, [True] * len(ids))

    # Baseline: your saved tfidf-logreg-v1 predictions on the full dev set.
    saved = {r["example_id"]: r for r in read_jsonl(TFIDF_PREDS)}
    missing = [i for i in ids if i not in saved]
    if missing:
        raise SystemExit(f"{len(missing)} dev IDs missing from {TFIDF_PREDS}")
    base = to_set("tfidf-logreg-v1", [saved[i]["predicted_label"] for i in ids])

    scenarios = {}
    scenarios["control: identical retrain"] = lambda: tfidf_lr(tx, ty, dx)
    scenarios["unigrams only"] = lambda: tfidf_lr(tx, ty, dx, ngram=(1, 1))
    scenarios["min_df=5"] = lambda: tfidf_lr(tx, ty, dx, min_df=5)
    scenarios["strong regularisation (C=0.1)"] = lambda: tfidf_lr(tx, ty, dx, C=0.1)

    def small(frac):
        def f():
            xs, _, ys, _ = train_test_split(tx, ty, train_size=frac, stratify=ty, random_state=42)
            return tfidf_lr(xs, ys, dx)
        return f

    scenarios["50% of training data"] = small(0.5)
    scenarios["20% of training data"] = small(0.2)
    scenarios["10% label noise in training"] = lambda: tfidf_lr(tx, noisy_labels(ty, 0.10, 42), dx)
    scenarios["30% label noise in training"] = lambda: tfidf_lr(tx, noisy_labels(ty, 0.30, 42), dx)
    if a.with_embeddings:
        scenarios["MiniLM embeddings + LR (alternative model)"] = lambda: embeddings_lr(tx, ty, dx)

    cfg = RegressionConfig(n_bootstrap=a.n_bootstrap)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fn in scenarios.items():
        print(f"training: {name} ...", flush=True)
        cand = to_set(name.replace(" ", "_").replace(":", "").replace("%", "pct")
                      .replace("(", "").replace(")", "").replace("=", ""), fn())
        cand.save(OUT / f"{cand.run_id}.json")
        r = compare(base, cand, cfg)
        rows.append({"scenario": name, **r.to_dict()})
        if name.startswith("control"):
            agree = sum(x == y for x, y in zip(base.y_pred, cand.y_pred)) / len(ids)
            print(f"  control agreement with saved v1 predictions: {agree:.1%} "
                  f"(accuracy {r.candidate_accuracy:.4f} vs saved {saved_acc})")
            if agree < 0.99:
                print("  WARNING: retrain does not reproduce v1 - your v1 config differs from the one "
                      "used here (see BaselineConfig). Deltas below include that difference.")

    print(f"\nBaseline tfidf-logreg-v1 on full dev (n={len(ids)}): "
          f"macro-F1 {rows[0]['baseline_macro_f1']:.4f}, accuracy {rows[0]['baseline_accuracy']:.4f}\n")
    print("| Candidate | macro-F1 | delta | 95% CI | accuracy | status |\n|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scenario']} | {r['candidate_macro_f1']:.4f} | {r['delta_macro_f1']:+.4f} | "
              f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['candidate_accuracy']:.4f} | {r['status']} |")

    Path(a.out).write_text(json.dumps({"baseline": "tfidf-logreg-v1", "n_examples": len(ids),
                                       "dev_fingerprint": fp, "config": cfg.__dict__, "results": rows},
                                      indent=2), encoding="utf-8")
    print(f"\nSaved: {a.out}  (candidate predictions in {OUT})")


if __name__ == "__main__":
    main()