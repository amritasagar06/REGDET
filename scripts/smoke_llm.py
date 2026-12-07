import json

from datasets import load_dataset

from regdet.systems.llm_classifier import LLMClassifier, status_counts

labels = load_dataset("PolyAI/banking77", split="train").features["label"].names
with open("data/banking77/dev.jsonl", encoding="utf-8") as f:
    texts = [json.loads(line)["text"] for line in f if line.strip()][:20]

clf = LLMClassifier.from_env(labels, min_interval_s=2.0)
preds = clf.classify_batch(texts, on_progress=lambda i, n: print(f"{i}/{n}", end="\r"))
print("\nmodel:", clf.model, "| prompt:", clf.prompt_version)
print(status_counts(preds))
bad = next((p for p in preds if p.error), None)
if bad:
    print("first error:", bad.status.value, "|", bad.error)
for p in preds[:5]:
    lat = f"{p.latency_ms:.0f}ms" if p.latency_ms is not None else "n/a"
    print(p.status.value, p.label, lat, p.prompt_tokens, p.completion_tokens, "|", p.text[:60])