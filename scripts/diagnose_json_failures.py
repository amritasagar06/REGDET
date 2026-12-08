"""Re-run the examples that hit Groq's 400 'Failed to validate JSON' with different max_tokens.
Read-only diagnostic: writes nothing. Costs ~ (#failures x 3) API calls.

  python scripts/diagnose_json_failures.py
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import json
from pathlib import Path

from regdet.systems.llm_classifier import LLMClassifier

CKPT = Path("reports/predictions/llm_dev_predictions.jsonl")
DEV = Path("data/banking77/dev.jsonl")
LABELS = Path("data/banking77/labels.json")


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    labels = [x["name"] for x in sorted(json.loads(LABELS.read_text(encoding="utf-8")), key=lambda x: x["id"])]
    text = {}
    for l in DEV.read_text(encoding="utf-8").splitlines():
        if l.strip():
            j = json.loads(l)
            text[j["id"]] = j["text"]
    last = {}
    for l in CKPT.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            last[r["example_id"]] = r
    failing = [i for i, r in last.items() if r["status"] in ("api_error", "invalid_output") and "JSON" in (r.get("error") or "")]
    print(f"{len(failing)} examples with JSON-generation failures\n")
    for mt in (512, 1024, 2048):
        clf = LLMClassifier.from_env(labels, max_tokens=mt, min_interval_s=2.0)
        res = [clf.classify(text[i]) for i in failing]
        ok = sum(p.status.value == "ok" for p in res)
        toks = [p.completion_tokens for p in res if p.completion_tokens]
        print(f"max_tokens={mt}: ok={ok}/{len(res)}  statuses={sorted({p.status.value for p in res})}  "
              f"completion_tokens(max)={max(toks) if toks else 'n/a'}")
    sample = clf.classify(text[failing[0]])
    print("\nSample failure raw body:", (sample.raw_response or sample.error)[:500])


if __name__ == "__main__":
    main()