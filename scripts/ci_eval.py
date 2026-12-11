"""Deterministic end-to-end check for CI and Docker. No API key, no network, no cost.

A fake model client stands in for the provider. Everything else is the real pipeline:
dataset -> prompt -> LLMClassifier (parsing and label validation) -> regression detector.

It must PASS an unchanged candidate and FAIL a deliberately degraded one.
This tests the pipeline, NOT the quality of the model or the prompt.

  python scripts/ci_eval.py
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from export_predictions import stratified_subset

from regdet.evaluation.regression import INVALID, PredictionSet, Status, compare
from regdet.systems.llm_classifier import LLMClassifier, load_prompt_template

DATA = ROOT / "data" / "banking77"


class FakeClient:
    """Mimics client.chat.completions.create. Answers correctly, except for a fixed
    share (error_rate) of queries, chosen by hashing the text so every run is identical."""

    def __init__(self, gold: dict[str, str], labels: list[str], error_rate: float = 0.0):
        self.gold, self.labels, self.error_rate = gold, labels, error_rate
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, **_):
        query = messages[-1]["content"].removeprefix("<customer_query>\n").removesuffix("\n</customer_query>")
        label = self.gold[query]
        if int(hashlib.sha256(query.encode()).hexdigest()[:8], 16) / 16**8 < self.error_rate:
            label = self.labels[(self.labels.index(label) + 1) % len(self.labels)]
        message = SimpleNamespace(content=json.dumps({"label": label}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def predict(run_id: str, examples: list[dict], labels: list[str], error_rate: float) -> PredictionSet:
    gold = {ex["text"].strip(): ex["label_name"] for ex in examples}
    classifier = LLMClassifier(
        labels,
        FakeClient(gold, labels, error_rate),
        prompt_template=load_prompt_template(ROOT / "prompts" / "banking77_classifier.txt"),
    )
    preds = classifier.classify_batch([ex["text"] for ex in examples])
    return PredictionSet(
        run_id=run_id,
        dataset_fingerprint=hashlib.sha256((DATA / "dev.jsonl").read_bytes()).hexdigest()[:16],
        labels=labels,
        ids=[ex["id"] for ex in examples],
        y_true=[ex["label_name"] for ex in examples],
        y_pred=[p.label or INVALID for p in preds],
        ok=[p.label is not None for p in preds],
    )


def main() -> int:
    items = json.loads((DATA / "labels.json").read_text(encoding="utf-8"))
    labels = [x["name"] for x in sorted(items, key=lambda x: x["id"])]
    with open(DATA / "dev.jsonl", encoding="utf-8") as f:
        dev = [json.loads(line) for line in f if line.strip()]
    wanted = set(stratified_subset(dev, n_per_class=5, seed=42))
    examples = [ex for ex in dev if ex["id"] in wanted]

    baseline = predict("mock-baseline", examples, labels, error_rate=0.0)
    cases = [("unchanged", 0.0, Status.PASS), ("degraded", 0.25, Status.FAILED)]
    failed = False
    for name, error_rate, expected in cases:
        result = compare(baseline, predict(f"mock-{name}", examples, labels, error_rate))
        ok = result.status is expected
        failed = failed or not ok
        print(f"{name:<10} n={result.n_examples} macro-F1 delta={result.delta_macro_f1:+.4f} "
              f"status={result.status.value:<7} expected={expected.value:<7} {'OK' if ok else 'WRONG'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
