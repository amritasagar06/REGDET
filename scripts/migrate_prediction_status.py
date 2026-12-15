"""One-off: relabel legacy "failed" records as "invalid_output".

Refuses unless the run summary proves every failure was an invalid output.

  python scripts/migrate_prediction_status.py reports/predictions/llm_dev.json \\
      reports/predictions/llm_dev_run_summary.json
"""
import json
import sys
from pathlib import Path


def migrate(predictions: dict, summary: dict) -> int:
    counts = summary.get("status_counts") or {}
    failed = [r for r in predictions["records"] if r.get("status") == "failed"]
    if not failed:
        return 0
    if counts.get("api_error", 0) or counts.get("empty_input", 0):
        raise ValueError("the run had API errors or empty inputs; the causes cannot be told apart")
    if counts.get("invalid_output", 0) != len(failed):
        raise ValueError(f"summary reports {counts.get('invalid_output', 0)} invalid outputs, "
                         f"file has {len(failed)} failed records")
    for r in failed:
        r["status"] = "invalid_output"
    return len(failed)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    pred_path, summary_path = Path(argv[0]), Path(argv[1])
    predictions = json.loads(pred_path.read_text(encoding="utf-8"))
    try:
        n = migrate(predictions, json.loads(summary_path.read_text(encoding="utf-8")))
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    if n:
        pred_path.write_text(json.dumps(predictions), encoding="utf-8")
    print(f"updated {n} records")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
