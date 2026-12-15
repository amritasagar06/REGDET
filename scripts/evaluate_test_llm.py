"""Optional: the frozen LLM configuration on a fixed test subset (5 per intent, 385 calls).

Resumable: re-run the same command after a quota stop. Refuses to overwrite a finished report.

  python scripts/evaluate_test_llm.py
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from regdet.evaluation.metrics import compute_metrics
from regdet.gate import Gate, load_config, record
from regdet.models import CaseResult
from regdet.systems.llm_classifier import client_from_env
from regdet.taxonomy import Taxonomy

OUT = Path("reports/test_llm.json")


def main() -> int:
    if OUT.exists():
        print(f"REFUSED: {OUT} exists. The test split is evaluated once.", file=sys.stderr)
        return 2
    load_dotenv()
    config = replace(load_config("gate/config.json"), data="data/banking77/test.jsonl",
                     recordings="reports/test_llm_recordings.jsonl")
    gate = Gate(config)
    code = record(gate, client_from_env())
    if code:
        return code
    preds, _ = gate.replay()
    assert preds is not None  # record() returned 0, so nothing is missing
    results = [CaseResult(case_id=i, expected_category=t, predicted_category=p if ok else None,
                          error=None if ok else "no category: invalid output")
               for i, t, p, ok in zip(preds.ids, preds.y_true, preds.y_pred, preds.ok)]
    m = compute_metrics(results, Taxonomy.from_json(config.labels))
    report = {"system": preds.run_id, "split": "test", "n": len(results),
              "subset": {"n_per_class": config.n_per_class, "seed": config.seed},
              "counts": m["counts"],
              **{k: m["aggregate"][k] for k in ("accuracy", "macro_f1", "weighted_f1")}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    preds.save("reports/test_llm_predictions.json")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
