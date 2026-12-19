"""Regression gate: replay recorded responses and compare with the approved baseline.

  python -m regdet.gate check      # what CI runs; no key, no network
  python -m regdet.gate record     # call the real model for requests with no recording
  python -m regdet.gate seed FILE  # reuse responses from an export_predictions checkpoint
  python -m regdet.gate approve    # accept the current replayed result as the baseline

Experiments: `record` and `check` accept --prompt, --recordings and --model; `check --out DIR`
saves predictions and a summary for the dashboard. The approved baseline is never changed by them.

Exit codes: 0 PASS/WARNING, 1 FAILED, 2 pairing or usage error, 3 INCONCLUSIVE,
4 recording stopped early, 5 evaluation required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from .dashboard_data import metrics_from_predictions
from .evaluation.regression import PairingError, PredictionSet, Status, compare
from .manifest import build_manifest, write_manifest
from .records import PredictionRecord, to_prediction_set
from .replay import CacheMiss, RecordingClient, Recordings, ReplayClient, request_key
from .subset import stratified_subset
from .systems.llm_classifier import LLMClassifier, client_from_env, load_prompt_template
from .taxonomy import Taxonomy

EXIT_OK, EXIT_FAILED, EXIT_ERROR, EXIT_INCONCLUSIVE, EXIT_STOPPED, EXIT_REQUIRED = 0, 1, 2, 3, 4, 5
MAX_CONSECUTIVE_ERRORS = 5


@dataclass(frozen=True)
class GateConfig:
    model: str
    prompt: str
    data: str
    labels: str
    recordings: str
    baseline: str
    max_tokens: int
    json_mode: bool
    n_per_class: int
    seed: int


def load_config(path: str | Path) -> GateConfig:
    return GateConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


class Gate:
    def __init__(self, config: GateConfig):
        self.config = config
        self.labels = list(Taxonomy.from_json(config.labels).labels)
        with open(config.data, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        wanted = set(stratified_subset(rows, config.n_per_class, config.seed))
        self.examples = [r for r in rows if r["id"] in wanted]
        self.template = load_prompt_template(Path(config.prompt))
        self.recordings = Recordings(config.recordings)
        self.predictions: list = []   # LLM predictions of the last replay (tokens, latency)

    def classifier(self, client, **kwargs) -> LLMClassifier:
        c = self.config
        return LLMClassifier(self.labels, client, model=c.model, prompt_template=self.template,
                             max_tokens=c.max_tokens, json_mode=c.json_mode, **kwargs)

    @property
    def prompt_version(self) -> str:
        return self.classifier(client=None).prompt_version

    @property
    def fingerprint(self) -> str:
        body = [self.labels, [[e["id"], e["text"], e["label_name"]] for e in self.examples]]
        return hashlib.sha256(json.dumps(body).encode("utf-8")).hexdigest()[:16]

    def replay(self) -> tuple[PredictionSet | None, list[dict]]:
        """(predictions, examples with no recording). Predictions are None if any are missing."""
        clf = self.classifier(ReplayClient(self.recordings))
        preds, missing = [], []
        for ex in self.examples:
            try:
                preds.append(clf.classify(ex["text"]))
            except CacheMiss:
                missing.append(ex)
        if missing:
            return None, missing
        self.predictions = preds
        records = [PredictionRecord.from_llm(e["id"], e["label_name"], p)
                   for e, p in zip(self.examples, preds)]
        run_id = f"llm-{self.config.model.replace('/', '_')}-{clf.prompt_version}"
        return to_prediction_set(run_id, self.fingerprint, self.labels, records), []


def _required(message: str) -> int:
    print(f"EVALUATION REQUIRED: {message}\nRun `python -m regdet.gate record`, then `check`, "
          f"and `approve` if the result is acceptable.", file=sys.stderr)
    return EXIT_REQUIRED


def usage_summary(preds: list) -> dict:
    """Token use of a replayed run. Calls without provider usage are counted, never guessed."""
    with_usage = [p for p in preds if p.prompt_tokens is not None and p.completion_tokens is not None]
    n = len(with_usage)
    return {"calls": len(preds), "calls_with_usage": n,
            "prompt_tokens": sum(p.prompt_tokens for p in with_usage),
            "completion_tokens": sum(p.completion_tokens for p in with_usage),
            "mean_prompt_tokens": round(sum(p.prompt_tokens for p in with_usage) / n, 1) if n else None}


def per_intent(ps: PredictionSet) -> dict[str, float]:
    return {r["label"]: r["f1"] for r in metrics_from_predictions(ps)["per_class"]}


def write_outputs(gate: Gate, baseline: PredictionSet, candidate: PredictionSet, result, out_dir: str) -> None:
    """Save everything the dashboard and the case study need into `out_dir`."""
    out = Path(out_dir)
    baseline.save(out / "predictions" / f"{baseline.run_id}.json")
    candidate.save(out / "predictions" / f"{candidate.run_id}.json")
    result.save(out / f"regression_{baseline.run_id}_vs_{candidate.run_id}.json")
    summary = {"run_id": candidate.run_id, "model": gate.config.model, "prompt": gate.config.prompt,
               "prompt_version": gate.prompt_version, "status": result.status.value,
               "delta_macro_f1": result.delta_macro_f1, "ci": [result.ci_low, result.ci_high],
               "baseline_invalid_rate": result.baseline_invalid_rate,
               "candidate_invalid_rate": result.candidate_invalid_rate,
               "usage": usage_summary(gate.predictions),
               "per_intent_f1": {"baseline": per_intent(baseline), "candidate": per_intent(candidate)}}
    (out / f"experiment_{candidate.run_id}.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                           encoding="utf-8", newline="\n")


def check(gate: Gate, baseline_path: str, out_dir: str | None = None) -> int:
    candidate, missing = gate.replay()
    if candidate is None:
        return _required(f"{len(missing)} of {len(gate.examples)} requests have no recording "
                         f"(prompt, model, settings or data changed).")
    if not Path(baseline_path).exists():
        return _required(f"no approved baseline at {baseline_path}.")
    baseline = PredictionSet.load(baseline_path)
    try:
        result = compare(baseline, candidate)
    except PairingError as e:
        print(f"PAIRING ERROR: {e}. The evaluation data changed; review and `approve` a new baseline.",
              file=sys.stderr)
        return EXIT_ERROR
    print(result.explain())
    if out_dir:
        write_outputs(gate, baseline, candidate, result, out_dir)
        print(f"saved to {out_dir}")
    return {Status.FAILED: EXIT_FAILED, Status.INCONCLUSIVE: EXIT_INCONCLUSIVE}.get(result.status, EXIT_OK)


def approve(gate: Gate, baseline_path: str) -> int:
    candidate, missing = gate.replay()
    if candidate is None:
        return _required(f"{len(missing)} requests have no recording.")
    candidate.save(baseline_path)
    manifest_path = Path(baseline_path).with_name("manifest_baseline.json")
    write_manifest(manifest_path, build_manifest(asdict(gate.config), candidate, gate.prompt_version))
    invalid = candidate.statuses.count("invalid_output")
    correct = sum(t == p for t, p in zip(candidate.y_true, candidate.y_pred))
    print(f"Approved {candidate.run_id}: {correct}/{len(candidate.ids)} correct, {invalid} invalid "
          f"-> {baseline_path} (+ manifest_baseline.json)")
    return EXIT_OK


def record(gate: Gate, client, min_interval: float = 2.0) -> int:
    _, missing = gate.replay()
    print(f"{len(gate.examples) - len(missing)} already recorded, {len(missing)} to call")
    clf = gate.classifier(RecordingClient(client, gate.recordings), min_interval_s=min_interval)
    consecutive = 0
    for n, ex in enumerate(missing, 1):
        pred = clf.classify(ex["text"])
        consecutive = consecutive + 1 if pred.status.value == "api_error" else 0
        if consecutive >= MAX_CONSECUTIVE_ERRORS:
            print(f"STOPPED after {consecutive} API errors in a row: {pred.error}\n"
                  f"Re-run later to resume.", file=sys.stderr)
            return EXIT_STOPPED
        if n % 10 == 0 or n == len(missing):
            print(f"  {n}/{len(missing)}  last status: {pred.status.value}")
    _, still_missing = gate.replay()
    print(f"still missing: {len(still_missing)}")
    return EXIT_STOPPED if still_missing else EXIT_OK


def seed(gate: Gate, checkpoint_path: str) -> int:
    """Record the responses of an earlier run with the same prompt, model and settings."""
    with open(checkpoint_path, encoding="utf-8") as f:
        saved = {r["example_id"]: r for r in map(json.loads, filter(str.strip, f))}
    c = gate.config
    version = gate.prompt_version
    used = 0
    for ex in gate.examples:
        r = saved.get(ex["id"])
        if r is None or r["status"] not in ("ok", "invalid_output") or r.get("text") != ex["text"]:
            continue
        if (r.get("model"), r.get("prompt_version"), r.get("json_mode", True),
                r.get("max_tokens", 512)) != (c.model, version, c.json_mode, c.max_tokens):
            continue
        unusable = str(r.get("error") or "").startswith("BadRequestError")

        def create(**request):
            gate.recordings.add(request_key(request), None if unusable else r.get("raw_response"),
                                r.get("prompt_tokens"), r.get("completion_tokens"))
            message = SimpleNamespace(content=r.get("raw_response"))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        gate.classifier(client).classify(ex["text"])
        used += 1
    _, missing = gate.replay()
    print(f"seeded from {used} saved responses; still missing: {len(missing)}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m regdet.gate")
    ap.add_argument("command", choices=["check", "record", "seed", "approve"])
    ap.add_argument("checkpoint", nargs="?", help="seed only")
    ap.add_argument("--config", default="gate/config.json")
    ap.add_argument("--baseline", help="override the baseline path (CI uses the target branch's)")
    ap.add_argument("--prompt", help="experiment: use this prompt file instead of the configured one")
    ap.add_argument("--recordings", help="experiment: use this recordings file")
    ap.add_argument("--model", help="experiment: use this model id (the baseline stays the approved one)")
    ap.add_argument("--out", help="check: also save predictions, regression and a summary here")
    ap.add_argument("--min-interval", type=float, default=2.0, help="record: seconds between calls")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    config = load_config(a.config)
    overrides = {k: v for k, v in (("prompt", a.prompt), ("recordings", a.recordings), ("model", a.model)) if v}
    if overrides and a.command in ("approve", "seed"):
        ap.error("--prompt, --recordings and --model are for experiments: use them with check or record")
    gate = Gate(replace(config, **overrides))
    baseline = a.baseline or gate.config.baseline
    if a.command == "check":
        return check(gate, baseline, a.out)
    if a.command == "approve":
        return approve(gate, baseline)
    if a.command == "seed":
        if not a.checkpoint:
            ap.error("seed needs the checkpoint file")
        return seed(gate, a.checkpoint)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    return record(gate, client_from_env(), a.min_interval)


if __name__ == "__main__":
    sys.exit(main())
