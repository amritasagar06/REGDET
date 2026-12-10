"""Run the LLM on a fixed stratified dev subset (resumable) and export paired
PredictionSet files for TF-IDF and the LLM.

  python scripts/export_predictions.py --limit 10      # smoke test (10 API calls)
  python scripts/export_predictions.py                 # full subset (5 per intent = 385 calls)
  python scripts/export_predictions.py --n-per-class 10 --min-interval 2.0

Re-running resumes from reports/predictions/llm_dev_predictions<_tag>.jsonl. Only dev data is used.
Resuming under a different model / prompt / json mode / max_tokens is refused (use --tag).

  --tag run2          separate checkpoint/outputs (llm_dev_run2.json) for a repeat run
  --no-json-mode      call the API without response_format=json_object
  --limit N           max NEW API calls this invocation (call-count budget)
  --max-cost-usd X    stop once this invocation's estimated cost reaches X (needs config/pricing.json)
"""
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from regdet.evaluation.regression import INVALID, PredictionSet
from regdet.ops import CostBudget, config_mismatch, load_pricing, summarize_records

DEV = Path("data/banking77/dev.jsonl")
LABELS = Path("data/banking77/labels.json")
TFIDF_PREDS = Path("reports/tfidf_baseline_dev_predictions.jsonl")
TFIDF_REPORT = Path("reports/tfidf_baseline_dev_report.json")
OUT = Path("reports/predictions")
DONE = {"ok", "invalid_output", "empty_input"}   # api_error records are retried on resume


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def load_labels() -> list[str]:
    items = json.loads(LABELS.read_text(encoding="utf-8"))
    return [x["name"] for x in sorted(items, key=lambda x: x["id"])]


def dev_fingerprint() -> str:
    if TFIDF_REPORT.exists():
        fp = json.loads(TFIDF_REPORT.read_text(encoding="utf-8")).get("dev_fingerprint")
        if fp:
            return fp
    return hashlib.sha256(DEV.read_bytes()).hexdigest()


def stratified_subset(dev: list[dict], n_per_class: int, seed: int) -> list[str]:
    by_label = defaultdict(list)
    for ex in dev:
        by_label[ex["label_name"]].append(ex["id"])
    rng = random.Random(seed)
    chosen = set()
    for name in sorted(by_label):
        ids = by_label[name]
        chosen.update(rng.sample(ids, min(n_per_class, len(ids))))
    return [ex["id"] for ex in dev if ex["id"] in chosen]      # keep dev order


def get_subset(dev, n_per_class, seed, fp) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "dev_subset_ids.json"
    meta = {"seed": seed, "n_per_class": n_per_class, "dev_fingerprint": fp}
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        if all(old.get(k) == v for k, v in meta.items()):
            return old["ids"]
    ids = stratified_subset(dev, n_per_class, seed)
    f.write_text(json.dumps({**meta, "ids": ids}), encoding="utf-8")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, help="max NEW API calls this invocation")
    ap.add_argument("--max-cost-usd", type=float,
                    help="stop once this invocation's estimated cost reaches this amount")
    ap.add_argument("--pricing-file", default="config/pricing.json")
    ap.add_argument("--min-interval", type=float, default=2.0, help="seconds between calls (rate limits)")
    ap.add_argument("--max-consecutive-errors", type=int, default=5,
                    help="stop the run after this many api_errors in a row (quota/outage guard)")
    ap.add_argument("--tag", default="", help="suffix for a separate run, e.g. run2 or nojson")
    ap.add_argument("--no-json-mode", action="store_true", help="disable provider JSON mode")
    a = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    labels = load_labels()
    dev = read_jsonl(DEV)
    dev_by_id = {ex["id"]: ex for ex in dev}
    fp = dev_fingerprint()
    subset = get_subset(dev, a.n_per_class, a.seed, fp)

    sfx = f"_{safe(a.tag)}" if a.tag else ""
    ckpt = OUT / f"llm_dev_predictions{sfx}.jsonl"
    recs: dict[str, dict] = {}
    if ckpt.exists():
        for r in read_jsonl(ckpt):
            recs[r["example_id"]] = r                        # last record per id wins
    todo = [i for i in subset if recs.get(i, {}).get("status") not in DONE]
    if a.limit is not None:
        todo = todo[: a.limit]
    print(f"subset={len(subset)}  already done={len(subset) - len([i for i in subset if i not in recs or recs[i]['status'] not in DONE])}  "
          f"to run now={len(todo)}")

    aborted = budget_stopped = False
    n_new = 0
    if todo:
        from regdet.systems.llm_classifier import LLMClassifier
        extra = {"json_mode": False} if a.no_json_mode else {}
        clf = LLMClassifier.from_env(labels, min_interval_s=a.min_interval, **extra)

        # Never resume under a different configuration: it would mix results silently.
        current = (clf.model, clf.prompt_version, clf.json_mode, clf.max_tokens)
        stale = config_mismatch(recs, subset, DONE, current)
        if stale:
            print(f"ERROR: checkpoint {ckpt} holds finished results from a different configuration "
                  f"(model, prompt_version, json_mode, max_tokens): {sorted(stale)}; "
                  f"current: {current}.\nReusing them would mix configurations. "
                  f"Use --tag <name> for a separate run, or delete the checkpoint.", file=sys.stderr)
            return 2

        budget = None
        if a.max_cost_usd is not None:
            budget_pricing = load_pricing(a.pricing_file, clf.model)
            if budget_pricing is None:
                print(f"ERROR: --max-cost-usd needs pricing for {clf.model!r} in {a.pricing_file}.",
                      file=sys.stderr)
                return 2
            budget = CostBudget(a.max_cost_usd, budget_pricing)

        consecutive = 0
        try:
            with ckpt.open("a", encoding="utf-8") as fh:
                for n, ex_id in enumerate(todo, 1):
                    if budget is not None and budget.exceeded():
                        budget_stopped = True
                        print(f"\nBUDGET: estimated cost ${budget.spent_usd:.6f} reached "
                              f"--max-cost-usd {a.max_cost_usd}. Stopping; re-run to resume.")
                        break
                    ex = dev_by_id[ex_id]
                    pred = clf.classify(ex["text"])
                    rec = {"example_id": ex_id, "true_label": ex["label_name"],
                           "model": clf.model, "prompt_version": clf.prompt_version,
                           "json_mode": clf.json_mode, "max_tokens": clf.max_tokens,
                           **pred.to_dict()}
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    recs[ex_id] = rec
                    n_new += 1
                    if budget is not None:
                        budget.add(rec)
                    if n % 10 == 0 or n == len(todo):
                        print(f"  {n}/{len(todo)}  last status: {pred.status.value}")
                    consecutive = consecutive + 1 if pred.status.value == "api_error" else 0
                    if consecutive >= a.max_consecutive_errors:
                        aborted = True
                        print(f"\nSTOPPED: {consecutive} api_errors in a row. Last error:\n  {pred.error}\n"
                              "Likely a rate/daily-token limit or an outage. Nothing was exported; "
                              "re-run the same command later to resume.", file=sys.stderr)
                        break
        except KeyboardInterrupt:
            print("Interrupted - exporting what has been collected so far.")

    if todo and aborted:
        return 4

    final_ids = [i for i in subset if i in recs]
    if not final_ids:
        print("No LLM predictions yet; nothing to export.")
        return 1
    versions = {(recs[i]["model"], recs[i]["prompt_version"]) for i in final_ids}
    if len(versions) != 1:
        print(f"ERROR: checkpoint mixes model/prompt versions {versions}. "
              f"Delete {ckpt} to start a clean run.", file=sys.stderr)
        return 2
    model, prompt_version = versions.pop()

    tfidf = {r["example_id"]: r for r in read_jsonl(TFIDF_PREDS)}
    missing = [i for i in final_ids if i not in tfidf]
    if missing:
        print(f"ERROR: {len(missing)} subset IDs missing from {TFIDF_PREDS}", file=sys.stderr)
        return 2

    set_fp = f"{fp[:16]}-{hashlib.sha256(','.join(final_ids).encode()).hexdigest()[:8]}"
    y_true = [dev_by_id[i]["label_name"] for i in final_ids]
    valid = set(labels)

    def build(run_id, rows, label_key):
        ok = [r["status"] == "ok" and r[label_key] in valid for r in rows]
        yp = [r[label_key] if o else INVALID for r, o in zip(rows, ok)]
        return PredictionSet(run_id, set_fp, labels, final_ids, y_true, yp, ok)

    tf_rows = [tfidf[i] for i in final_ids]
    llm_rows = [recs[i] for i in final_ids]
    tf_set = build(safe(tf_rows[0].get("system", "tfidf")), tf_rows, "predicted_label")
    run_name = f"llm-{model}-{prompt_version}" + (f"-{a.tag}" if a.tag else "")
    llm_set = build(safe(run_name), llm_rows, "label")
    tf_set.save(OUT / "tfidf_dev.json")
    llm_set.save(OUT / f"llm_dev{sfx}.json")

    statuses = defaultdict(int)
    for r in llm_rows:
        statuses[r["status"]] += 1
    json_modes = sorted({str(r.get("json_mode", True)) for r in llm_rows})
    complete = len(final_ids) == len(subset)
    summary = {"tag": a.tag or None, "json_mode": json_modes, "model": model,
               "prompt_version": prompt_version, "n_examples": len(final_ids),
               "n_subset": len(subset), "complete": complete, "budget_stopped": budget_stopped,
               "new_calls_this_invocation": n_new, "subset_fingerprint": set_fp,
               "status_counts": dict(statuses),
               "operations": summarize_records(llm_rows, load_pricing(a.pricing_file, model))}
    (OUT / f"llm_dev_run_summary{sfx}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nExported {len(final_ids)} paired examples -> {OUT}\\tfidf_dev.json, llm_dev{sfx}.json")
    print(json.dumps(summary, indent=2))
    if not complete:
        print(f"\nWARNING: PARTIAL export: {len(final_ids)} of {len(subset)} subset examples"
              f"{' (cost budget reached)' if budget_stopped else ''}. The subset is no longer stratified; "
              "treat any comparison as a smoke test, not a result.", file=sys.stderr)
    print("\nNext:\n  python scripts/regdet_compare.py --baseline reports/predictions/tfidf_dev.json "
          f"--candidate reports/predictions/llm_dev{sfx}.json\n"
          "  python scripts/validate_detector.py --base reports/predictions/tfidf_dev.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())