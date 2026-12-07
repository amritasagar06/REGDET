"""Build, save and print machine-readable evaluation reports."""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..models import RunRecord
from ..taxonomy import Taxonomy
from .metrics import compute_metrics

DATASET_NAME = "PolyAI/banking77"
SCHEMA_VERSION = 1
_INT_ARRAY = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]")


def build_report(run: RunRecord, taxonomy: Taxonomy, split: str) -> dict:
    """Metrics plus everything needed to know WHAT was evaluated."""
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "run_id": run.run_id,
            "prompt_version": run.prompt_version,
            "model": run.model,
            "provider": run.provider,
            "run_timestamp": run.timestamp,
            "partial": run.partial,
        },
        "dataset": {
            "name": DATASET_NAME,
            "split": split,
            "version": run.dataset_version,
            "hash": run.dataset_hash,
            "taxonomy_fingerprint": taxonomy.fingerprint,
            "num_labels": len(taxonomy),
        },
    }
    report.update(compute_metrics(run.results, taxonomy))
    return report


def _dump(report: dict) -> str:
    """Pretty JSON, but keep integer arrays (confusion-matrix rows) on one line."""
    text = json.dumps(report, indent=2)
    return _INT_ARRAY.sub(lambda m: "[" + ", ".join(re.split(r"\s*,\s*", m.group(1))) + "]", text)


def save_report(report: dict, out_dir: str | Path = "reports") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eval_{report['run']['run_id']}.json"
    path.write_text(_dump(report) + "\n", encoding="utf-8")
    return path


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compute an evaluation report from a saved run file.")
    ap.add_argument("--run", required=True, help="path to reports/run_*.json")
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"],
                    help="which dataset split the run evaluated")
    ap.add_argument("--labels", default="data/banking77/labels.json")
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args(argv)

    run = RunRecord.model_validate_json(Path(args.run).read_text(encoding="utf-8"))
    taxonomy = Taxonomy.from_json(args.labels)
    report = build_report(run, taxonomy, args.split)
    path = save_report(report, args.out_dir)

    agg, c = report["aggregate"], report["counts"]
    print(f"Run {run.run_id} ({run.model}, prompt {run.prompt_version}) on {args.split}")
    print(f"  examples: {c['total']}  answered: {c['answered']}  correct: {c['correct']}")
    print(f"  failures: invalid_output={c['invalid_output']} provider_error={c['provider_error']} "
          f"unknown={c['unknown_failure']}")
    print(f"  accuracy={agg['accuracy']:.4f}  macro_f1={agg['macro_f1']:.4f}  "
          f"weighted_f1={agg['weighted_f1']:.4f}")
    worst = sorted((p for p in report["per_class"] if p["support"] > 0), key=lambda p: p["f1"])[:5]
    print("  lowest-F1 intents: " + ", ".join(f"{p['label']} ({p['f1']:.2f})" for p in worst))
    print(f"  saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())