"""TF-IDF baseline on the held-out test split. Run it ONCE; it refuses to overwrite.

  python scripts/evaluate_test_split.py --split dev   # rehearsal, writes nothing
  python scripts/evaluate_test_split.py               # test split -> reports/test_tfidf.json

Uses the existing BaselineConfig. Do not change any model or prompt because of the result.
"""
import argparse
import json
import sys
from pathlib import Path

from regdet.evaluation.metrics import compute_metrics
from regdet.systems.tfidf_baseline import BASELINE_VERSION, TfidfBaseline, to_case_results
from regdet.taxonomy import Taxonomy

DATA = Path("data/banking77")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def scores(records: list[dict], taxonomy: Taxonomy) -> dict:
    m = compute_metrics(to_case_results(records), taxonomy)
    return {"n": m["counts"]["total"], "correct": m["counts"]["correct"],
            **{k: m["aggregate"][k] for k in ("accuracy", "macro_f1", "weighted_f1")}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--out", default="reports/test_tfidf.json")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.split == "test" and out.exists():
        print(f"REFUSED: {out} exists. The test split is evaluated once.", file=sys.stderr)
        return 2

    taxonomy = Taxonomy.from_json(DATA / "labels.json")
    train, rows = read_jsonl(DATA / "train.jsonl"), read_jsonl(DATA / f"{a.split}.jsonl")
    model = TfidfBaseline().fit([r["text"] for r in train], [r["label_name"] for r in train])
    records = model.predict([r["text"] for r in rows], example_ids=[r["id"] for r in rows],
                            true_labels=[r["label_name"] for r in rows])
    seen = {normalise(r["text"]) for r in train}
    unseen = [r for r in records if normalise(r["text"]) not in seen]

    report = {"system": BASELINE_VERSION, "split": a.split, "config": model.meta["config"],
              "all_rows": scores(records, taxonomy),
              "without_train_duplicates": scores(unseen, taxonomy)}
    print(json.dumps(report, indent=2))
    if a.split == "test":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
