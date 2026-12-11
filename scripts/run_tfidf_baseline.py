"""Train TF-IDF+LogReg on train.jsonl, predict dev.jsonl, write a run file and
an eval report in the same format as the LLM runs. Never reads test.jsonl."""
import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from regdet.evaluation.eval_report import build_report, save_report
from regdet.io import dataset_hash as compute_dataset_hash
from regdet.io import load_dataset
from regdet.models import RunRecord
from regdet.systems.tfidf_baseline import (
    BASELINE_VERSION,
    TfidfBaseline,
    to_case_results,
)
from regdet.taxonomy import Taxonomy


def read_jsonl(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/banking77")
    ap.add_argument("--model-dir", default="artifacts/tfidf_baseline")
    ap.add_argument("--reports-dir", default="reports")
    a = ap.parse_args()

    d = Path(a.data_dir)
    taxonomy = Taxonomy.from_json(d / "labels.json")
    train, dev = read_jsonl(d / "train.jsonl"), read_jsonl(d / "dev.jsonl")
    dataset_version, dev_cases = load_dataset(str(d / "dev.jsonl"))  # same loader/validation as LLM runs

    for name, rows in (("train", train), ("dev", dev)):
        bad = {r["label_name"] for r in rows if r["label_name"] not in taxonomy}
        if bad:
            raise SystemExit(f"{name}: labels not in taxonomy: {sorted(bad)[:5]}")

    xtr, ytr = [r["text"] for r in train], [r["label_name"] for r in train]
    xdev, ydev = [r["text"] for r in dev], [r["label_name"] for r in dev]
    ids = [r["id"] for r in dev]

    overlap = len(set(xtr) & set(xdev))
    print(f"train={len(xtr)} dev={len(xdev)} exact-text overlap={overlap}")

    model = TfidfBaseline().fit(xtr, ytr, train_fingerprint=sha256(d / "train.jsonl"))
    model.save(a.model_dir)

    records = model.predict(xdev, example_ids=ids, true_labels=ydev)
    now = datetime.now(UTC)
    run = RunRecord(
        run_id=now.strftime("%Y%m%d-%H%M%S") + "-tfidf",
        prompt_version=BASELINE_VERSION,   # no prompt; records the baseline version
        model="tfidf-logreg",
        provider="local",
        dataset_version=dataset_version,
        timestamp=now.isoformat(timespec="seconds"),
        results=to_case_results(records),
        dataset_hash=compute_dataset_hash(dev_cases),
    )

    rep_dir = Path(a.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"run_{run.run_id}.json").write_text(run.model_dump_json(indent=2), encoding="utf-8")

    report = build_report(run, taxonomy, "dev")
    report["baseline"] = {"meta": model.meta}
    path = save_report(report, rep_dir)

    agg, c = report["aggregate"], report["counts"]

    # Inputs for export_predictions.py and real_regressions.py.
    (rep_dir / "tfidf_baseline_dev_predictions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (rep_dir / "tfidf_baseline_dev_report.json").write_text(
        json.dumps({"dev_fingerprint": sha256(d / "dev.jsonl"), "metrics": agg}, indent=2), encoding="utf-8")
    print(f"answered={c['answered']}/{c['total']} correct={c['correct']}")
    print(f"accuracy={agg['accuracy']:.4f} macro_f1={agg['macro_f1']:.4f} weighted_f1={agg['weighted_f1']:.4f}")
    print(f"saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())