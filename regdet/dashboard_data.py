"""Load saved REGDET reports for the dashboard (Day 8).

Pure Python + numpy, no Streamlit import, so everything here is unit-tested.
Nothing is hard-coded: every number the dashboard shows comes from a saved file.

Files understood (all under the reports folder):
  eval_*.json                          evaluation reports (Day 3), shown exactly as saved
  predictions/*.json                   PredictionSet files (Day 6), scored here with the same
                                       rules as the regression detector
  predictions/llm_dev_run_summary*.json  operations summary (Day 7), paired by file name
  regression_*.json                    regression results (Day 6)
  detector_validation.json, real_regressions.json, aa_llm_noise.json   Day 6 evidence
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from regdet.evaluation.regression import PredictionSet, RegressionConfig

STATUSES = ("PASS", "WARNING", "FAILED", "INCONCLUSIVE")
_FAILURE_KEYS = ("invalid_output", "provider_error", "unknown_failure")
_EVAL_KEYS = ("run", "dataset", "counts", "aggregate", "per_class", "confusion_matrix")
_REGRESSION_KEYS = (
    "status", "reason", "baseline_run", "candidate_run", "dataset_fingerprint", "n_examples",
    "baseline_macro_f1", "candidate_macro_f1", "delta_macro_f1", "ci_low", "ci_high",
    "baseline_accuracy", "candidate_accuracy", "mcnemar_p",
    "baseline_failure_rate", "candidate_failure_rate",
)
VALIDATION_FILES = {
    "detector": "detector_validation.json",
    "real": "real_regressions.json",
    "aa": "aa_llm_noise.json",
}


class ReportError(ValueError):
    """A saved file is readable but does not have the expected content."""


@dataclass
class RunView:
    """One evaluated system on one set of examples, normalised for display."""
    key: str                          # path relative to the reports folder
    kind: str                         # "eval report" | "predictions"
    run_id: str
    model: str | None
    prompt_version: str | None
    provider: str | None
    split: str | None
    timestamp: str | None
    timestamp_basis: str              # "run" | "file saved"
    dataset_hash: str | None
    taxonomy_fingerprint: str | None
    set_fingerprint: str | None       # PredictionSet.dataset_fingerprint (predictions only)
    n_labels: int
    counts: dict
    aggregate: dict
    per_class: list[dict]
    labels: list[str]
    matrix: list[list[int]]
    unanswered_per_class: list[int]
    operations: dict | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.run_id} · {self.kind} · n={self.counts.get('total', '?')}"


@dataclass
class ScanResult:
    runs: list[RunView] = field(default_factory=list)
    regressions: list[dict] = field(default_factory=list)
    validation: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _need(d, keys: tuple[str, ...], what: str) -> None:
    if not isinstance(d, dict):
        raise ReportError(f"{what} is not a JSON object")
    missing = [k for k in keys if k not in d]
    if missing:
        raise ReportError(f"{what} is missing field(s): {', '.join(missing)}")


def _describe(exc: Exception) -> str:
    if isinstance(exc, json.JSONDecodeError):
        return f"not valid JSON ({exc.msg}, line {exc.lineno})"
    if isinstance(exc, KeyError):
        return f"missing field {exc}"
    return str(exc) or type(exc).__name__


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _file_time(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Scoring a PredictionSet (same rules as regdet.evaluation.regression)
# --------------------------------------------------------------------------- #
def metrics_from_predictions(ps: PredictionSet) -> dict:
    """Metrics, per-class table and confusion matrix for one prediction file.

    Invalid outputs / provider failures count as wrong and stay in the denominator
    (they are the 'unanswered' column). Macro averages run over ALL labels, exactly
    like the regression detector, so numbers agree with regression_*.json.
    """
    labels = list(ps.labels)
    k, n = len(labels), len(ps.ids)
    if n == 0:
        raise ReportError("prediction file has no records")
    index = {name: i for i, name in enumerate(labels)}
    try:
        t = np.array([index[x] for x in ps.y_true], dtype=np.int64)
    except KeyError as e:
        raise ReportError(f"y_true contains a label outside the label list: {e}") from None
    p = np.array([index.get(x, k) if ok else k for x, ok in zip(ps.y_pred, ps.ok, strict=True)],
                 dtype=np.int64)

    cm = np.zeros((k, k + 1), dtype=np.int64)       # last column = no valid answer
    np.add.at(cm, (t, p), 1)
    matrix, unanswered = cm[:, :k], cm[:, k]
    tp = np.diag(matrix).astype(float)
    pred_c = matrix.sum(axis=0).astype(float)
    true_c = cm.sum(axis=1).astype(float)

    def div(a, b):
        return np.divide(a, b, out=np.zeros(k), where=b > 0)

    precision, recall, f1 = div(tp, pred_c), div(tp, true_c), div(2 * tp, pred_c + true_c)
    total_support = true_c.sum()
    answered = n - int(unanswered.sum())
    correct = int(tp.sum())

    aggregate = {
        "accuracy": correct / n,
        "accuracy_answered": correct / answered if answered else 0.0,
        "error_rate": int(unanswered.sum()) / n,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float((precision * true_c).sum() / total_support),
        "weighted_recall": float((recall * true_c).sum() / total_support),
        "weighted_f1": float((f1 * true_c).sum() / total_support),
        "n_classes_with_support": int((true_c > 0).sum()),
    }
    per_class = [
        {"label": labels[i], "id": i, "precision": float(precision[i]), "recall": float(recall[i]),
         "f1": float(f1[i]), "support": int(true_c[i]), "tp": int(tp[i]),
         "fp": int(pred_c[i] - tp[i]), "fn": int(true_c[i] - tp[i]), "unanswered": int(unanswered[i])}
        for i in range(k)
    ]
    return {
        "counts": {"total": n, "answered": answered, "correct": correct, "failed": int(unanswered.sum())},
        "aggregate": aggregate,
        "per_class": per_class,
        "labels": labels,
        "matrix": matrix.tolist(),
        "unanswered_per_class": unanswered.tolist(),
    }


# --------------------------------------------------------------------------- #
# Operations summary (Day 7)
# --------------------------------------------------------------------------- #
def normalize_ops(summary: dict) -> dict | None:
    """Day-7 summaries carry an 'operations' block; older ones have flat keys."""
    ops = summary.get("operations")
    if isinstance(ops, dict):
        return {**ops, "legacy": False}
    if "latency_ms_p50" in summary or "prompt_tokens_total" in summary:
        status = summary.get("status_counts") or {}
        return {
            "legacy": True,
            "requests": {
                "total": summary.get("n_examples"),
                "ok": status.get("ok", 0),
                "invalid_output": status.get("invalid_output", 0),
                "api_error": status.get("api_error", 0),
                "empty_input": status.get("empty_input", 0),
                "retries": summary.get("total_retries"),
            },
            "latency_ms": {"n": None, "mean": None, "p50": summary.get("latency_ms_p50"),
                           "p95": summary.get("latency_ms_p95"), "max": None},
            "tokens": {"prompt_total": summary.get("prompt_tokens_total"),
                       "completion_total": summary.get("completion_tokens_total"),
                       "calls_with_usage": summary.get("n_with_token_usage"),
                       "calls_missing_usage": None},
            "cost": None,
        }
    return None


def summary_path_for(pred_path: Path) -> Path | None:
    """llm_dev.json -> llm_dev_run_summary.json;  llm_dev_run2.json -> llm_dev_run_summary_run2.json."""
    stem = pred_path.stem
    prefix = "llm_dev"
    if not stem.startswith(prefix):
        return None
    return pred_path.with_name(f"llm_dev_run_summary{stem[len(prefix):]}.json")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_eval_report(path: Path, root: Path) -> RunView:
    d = _read_json(path)
    _need(d, _EVAL_KEYS, "eval report")
    run, ds, cm = d["run"], d["dataset"], d["confusion_matrix"]
    _need(run, ("run_id",), "'run' section")
    _need(cm, ("labels", "matrix"), "'confusion_matrix' section")
    for entry in d["per_class"]:
        _need(entry, ("label", "precision", "recall", "f1", "support"), "per_class entry")

    labels = list(cm["labels"])
    matrix = [[int(v) for v in row] for row in cm["matrix"]]
    if len(matrix) != len(labels) or any(len(r) != len(labels) for r in matrix):
        raise ReportError("confusion matrix is not square or does not match its labels")

    counts = dict(d["counts"])
    counts["failed"] = sum(int(counts.get(k, 0)) for k in _FAILURE_KEYS)
    notes = []
    if run.get("partial"):
        notes.append("Partial run (--limit): not a full evaluation of the split.")
    if run.get("provider") == "mock":
        notes.append("Mock provider: it answers with the gold labels, so this run tests the pipeline, "
                     "not model quality.")
    return RunView(
        key=_rel(path, root), kind="eval report", run_id=str(run["run_id"]),
        model=run.get("model"), prompt_version=run.get("prompt_version"), provider=run.get("provider"),
        split=ds.get("split"), timestamp=run.get("run_timestamp") or d.get("created_at"),
        timestamp_basis="run", dataset_hash=ds.get("hash"),
        taxonomy_fingerprint=ds.get("taxonomy_fingerprint"), set_fingerprint=None,
        n_labels=len(labels), counts=counts, aggregate=dict(d["aggregate"]),
        per_class=list(d["per_class"]), labels=labels, matrix=matrix,
        unanswered_per_class=list(cm.get("unanswered_per_class") or [0] * len(labels)),
        notes=notes,
    )


def load_prediction_run(path: Path, root: Path, data: dict) -> RunView:
    ps = PredictionSet.from_dict(data)
    m = metrics_from_predictions(ps)
    notes: list[str] = []
    model = prompt_version = None
    ops = None
    sp = summary_path_for(path)
    if sp is not None and sp.exists():
        try:
            summary = _read_json(sp)
            if not isinstance(summary, dict):
                raise ReportError("summary is not a JSON object")
            model, prompt_version = summary.get("model"), summary.get("prompt_version")
            ops = normalize_ops(summary)
            if summary.get("complete") is False:
                notes.append(
                    f"Partial export: {summary.get('n_examples')} of {summary.get('n_subset')} "
                    f"subset examples"
                    + (" (cost budget reached)." if summary.get("budget_stopped") else ".")
                    + " Treat results as a smoke test, not a benchmark."
                )
        except (OSError, ValueError) as e:
            notes.append(f"Operations summary {sp.name} could not be read: {_describe(e)}")
    return RunView(
        key=_rel(path, root), kind="predictions", run_id=ps.run_id, model=model,
        prompt_version=prompt_version, provider=None, split=None, timestamp=_file_time(path),
        timestamp_basis="file saved", dataset_hash=None, taxonomy_fingerprint=None,
        set_fingerprint=ps.dataset_fingerprint, n_labels=len(ps.labels), counts=m["counts"],
        aggregate=m["aggregate"], per_class=m["per_class"], labels=m["labels"], matrix=m["matrix"],
        unanswered_per_class=m["unanswered_per_class"], operations=ops, notes=notes,
    )


def load_regression(path: Path) -> dict:
    d = _read_json(path)
    _need(d, _REGRESSION_KEYS, "regression result")
    if d["status"] not in STATUSES:
        raise ReportError(f"unknown status {d['status']!r}")
    d.setdefault("per_class_regressions", [])
    d.setdefault("config", {})
    return d


def match_run(runs: list[RunView], run_id: str, set_fingerprint: str) -> RunView | None:
    """The prediction file a regression result was computed from (same run id AND same examples)."""
    for r in runs:
        if r.kind == "predictions" and r.run_id == run_id and r.set_fingerprint == set_fingerprint:
            return r
    return None


def top_confusions(run: RunView, n: int = 15) -> list[dict]:
    """Largest off-diagonal confusion-matrix cells: true intent -> wrongly predicted intent."""
    m = np.array(run.matrix, dtype=np.int64)
    if m.size == 0:
        return []
    np.fill_diagonal(m, 0)
    support = {c["label"]: c["support"] for c in run.per_class}
    rows = []
    for flat in np.argsort(m, axis=None, kind="stable")[::-1][:n]:
        i, j = divmod(int(flat), m.shape[1])
        if m[i, j] <= 0:
            break
        sup = support.get(run.labels[i]) or 0
        rows.append({"true_intent": run.labels[i], "predicted_intent": run.labels[j],
                     "count": int(m[i, j]), "share_of_true_intent": float(m[i, j] / sup) if sup else None})
    return rows


# --------------------------------------------------------------------------- #
# Plain-English explanations (all generated from saved numbers)
# --------------------------------------------------------------------------- #
def detector_settings(regressions: list[dict]) -> tuple[dict, bool]:
    """Thresholds the detector used: from the first saved regression result, else the code defaults."""
    for reg in regressions:
        if reg.get("config"):
            return {**asdict(RegressionConfig()), **reg["config"]}, True
    return asdict(RegressionConfig()), False


def run_story(run: RunView) -> list[str]:
    """What a run's numbers mean, as short sentences (markdown)."""
    c, a = run.counts, run.aggregate
    total = c.get("total") or 0
    if not total:
        return []
    lines = [(f"**{c.get('correct', 0)} of {total} examples ({a.get('accuracy', 0):.1%})** "
              f"were given the right intent.")]
    failed = c.get("failed", 0)
    if failed:
        lines.append(f"**{failed} ({failed / total:.1%})** got no usable answer (invalid output or provider "
                     f"error). They count as wrong in every metric, so a flaky system cannot look better "
                     f"than it is.")
    supports = {p["support"] for p in run.per_class if p["support"] > 0}
    same = " Every intent has the same number of examples here, so the two are equal." \
        if len(supports) == 1 and abs(a.get("macro_f1", 0) - a.get("weighted_f1", 0)) < 1e-9 else ""
    lines.append(f"**Macro-F1 {a.get('macro_f1', 0):.4f}** is the average F1 over {run.n_labels} intents, each "
                 f"intent counting equally. **Weighted-F1 {a.get('weighted_f1', 0):.4f}** weights each intent "
                 f"by its number of examples.{same}")
    covered = a.get("n_classes_with_support")
    if covered is not None and covered < run.n_labels:
        lines.append(f"Only **{covered} of {run.n_labels} intents** have examples in this set, so this is a "
                     f"partial run. Intents without examples score 0, which pulls macro-F1 down.")
    weak = sorted((p for p in run.per_class if p["support"] > 0 and p["f1"] < 1.0),
                  key=lambda p: (p["f1"], p["label"]))[:3]
    if weak:
        lines.append("Weakest intents: " + ", ".join(f"`{p['label']}` (F1 {p['f1']:.2f})" for p in weak)
                     + ". Check the per-intent table for why.")
    return lines


def explain_decision(reg: dict) -> dict:
    """Walk through the detector's rules (same order as regression._decide) for one saved result."""
    cfg = {**asdict(RegressionConfig()), **(reg.get("config") or {})}
    n, delta = reg["n_examples"], reg["delta_macro_f1"]
    lo, hi = reg["ci_low"], reg["ci_high"]
    # Results saved before invalid and error rates were split only have the combined failure rate.
    ib, ic = reg.get("baseline_invalid_rate", 0.0), reg.get("candidate_invalid_rate", 0.0)
    eb = reg.get("baseline_error_rate", reg["baseline_failure_rate"])
    ec = reg.get("candidate_error_rate", reg["candidate_failure_rate"])
    conf = reg.get("confidence") or cfg["confidence"]
    rise = ic - ib
    answered = round(n * (1 - ec))

    # (question, answer is yes, verdict, which answer decides, detail)
    rules = [
        ("Enough paired examples?", n >= cfg["min_examples"], "INCONCLUSIVE", False,
         f"{n} examples; at least {cfg['min_examples']} are needed for a trustworthy comparison."),
        ("Did invalid output rise sharply?",
         answered >= cfg["min_examples"] and rise >= cfg["fail_invalid_increase"] - 1e-9, "FAILED", True,
         f"Invalid output (of answered): {ib:.1%} -> {ic:.1%} over {answered} answered examples. FAILED needs "
         f"a rise of {cfg['fail_invalid_increase'] * 100:.0f} points with at least {cfg['min_examples']} answered."),
        ("Few enough provider errors?", max(eb, ec) <= cfg["max_failure_rate"], "INCONCLUSIVE", False,
         f"Provider/unknown errors: baseline {eb:.1%}, candidate {ec:.1%}; the limit is "
         f"{cfg['max_failure_rate']:.1%}."),
        ("Big drop that is clearly not noise?", delta <= -cfg["fail_delta"] and hi < 0, "FAILED", True,
         f"Macro-F1 change {delta:+.4f}. FAILED needs a drop of at least {cfg['fail_delta']} AND the whole "
         f"{conf:.0%} interval [{lo:+.4f}, {hi:+.4f}] below 0 (upper end {hi:+.4f})."),
        ("Any drop worth a warning?", delta <= -cfg["warn_delta"], "WARNING", True,
         f"Macro-F1 change {delta:+.4f} against a warning threshold of -{cfg['warn_delta']}."
         + ("" if hi < 0 else " The interval includes 0, so the drop may be noise.")),
        ("Did invalid output rise a little?", rise >= cfg["warn_invalid_increase"] - 1e-9, "WARNING", True,
         f"Invalid output changed by {rise * 100:+.1f} points; warning at "
         f"+{cfg['warn_invalid_increase'] * 100:.0f}."),
    ]
    steps, verdict = [], None
    for question, yes, stops_with, decides_on, detail in rules:
        if verdict is not None:
            steps.append({"Check": question, "Answer": "not reached",
                          "Detail": "A previous check already decided the verdict."})
            continue
        steps.append({"Check": question, "Answer": "Yes" if yes else "No", "Detail": detail})
        if yes == decides_on:
            verdict = stops_with
    derived = verdict or "PASS"
    return {"steps": steps, "derived_status": derived, "matches_saved": derived == reg["status"],
            "settings": cfg}


def compare_story(reg: dict) -> list[str]:
    """The comparison in plain sentences (markdown)."""
    conf = reg.get("confidence") or 0.95
    d, lo, hi = reg["delta_macro_f1"], reg["ci_low"], reg["ci_high"]
    lines = [(f"The candidate scores **macro-F1 {reg['candidate_macro_f1']:.4f}** against "
              f"**{reg['baseline_macro_f1']:.4f}** for the baseline: a change of **{d:+.4f}**.")]
    spans_zero = lo <= 0 <= hi
    lines.append(f"Over {reg['n_examples']} paired examples the {conf:.0%} confidence interval for that change "
                 f"is [{lo:+.4f}, {hi:+.4f}]. "
                 + ("It includes 0, so the data cannot rule out that the true change is zero (noise)."
                    if spans_zero else "It excludes 0, so the change is unlikely to be noise."))
    fb, fc = reg["baseline_failure_rate"], reg["candidate_failure_rate"]
    if (fb > 0 or fc > 0) and fb < 1 and fc < 1:
        acc_b = reg["baseline_accuracy"] / (1 - fb)
        acc_c = reg["candidate_accuracy"] / (1 - fc)
        line = (f"{fc:.1%} of candidate answers (baseline {fb:.1%}) had no valid label and count as wrong. "
                f"On the answers that were given, accuracy is {acc_c:.1%} for the candidate and "
                f"{acc_b:.1%} for the baseline.")
        if abs(acc_c - acc_b) <= 0.01 and d < 0:
            line += " That suggests most of the drop comes from unusable outputs rather than wrong labels."
        lines.append(line)
    lines.append(f"**Verdict: {reg['status']}.** {reg['reason'][:1].upper()}{reg['reason'][1:]}.")
    return lines


def detector_summary(d: dict) -> dict:
    """Headline numbers for detector_validation.json: false alarms and detection rate."""
    unchanged_runs = unchanged_flagged = changed_runs = changed_flagged = changed_failed = 0
    for name, r in (d.get("scenarios") or {}).items():
        c = r.get("status_counts") or {}
        runs = r.get("n_runs") or sum(c.get(s, 0) for s in STATUSES)
        flagged = c.get("WARNING", 0) + c.get("FAILED", 0)
        if name.lower().startswith("a/a"):
            unchanged_runs += runs
            unchanged_flagged += flagged
        else:
            changed_runs += runs
            changed_flagged += flagged
            changed_failed += c.get("FAILED", 0)
    return {"unchanged_runs": unchanged_runs, "false_alarms": unchanged_flagged,
            "changed_runs": changed_runs, "flagged": changed_flagged, "failed": changed_failed}


# --------------------------------------------------------------------------- #
# Validation evidence (Day 6 artefacts): tolerant row builders
# --------------------------------------------------------------------------- #
def detector_rows(d: dict) -> list[dict]:
    rows = []
    for name, r in (d.get("scenarios") or {}).items():
        c = r.get("status_counts") or {}
        runs = r.get("n_runs")
        flagged = (c.get("WARNING", 0) + c.get("FAILED", 0)) if c else None
        rows.append({"Scenario": name, "Runs": runs, **{s: c.get(s) for s in STATUSES},
                     "Flagged (%)": round(100 * flagged / runs) if runs and flagged is not None else None,
                     "Mean ΔF1": r.get("mean_delta_macro_f1"), "Worst ΔF1": r.get("min_delta_macro_f1")})
    return rows


def real_regression_rows(d: dict) -> list[dict]:
    return [{"Scenario": r.get("scenario"), "Baseline F1": r.get("baseline_macro_f1"),
             "Candidate F1": r.get("candidate_macro_f1"), "ΔF1": r.get("delta_macro_f1"),
             "CI low": r.get("ci_low"), "CI high": r.get("ci_high"),
             "Candidate accuracy": r.get("candidate_accuracy"), "Status": r.get("status")}
            for r in (d.get("results") or [])]


def aa_rows(d: dict) -> list[dict]:
    rows = []
    for label, key in (("All examples (failures count as wrong)", "result"),
                       ("Only examples valid in both runs", "valid_in_both_result")):
        r = d.get(key)
        if isinstance(r, dict):
            rows.append({"Comparison": label, "Examples": r.get("n_examples"),
                         "ΔF1": r.get("delta_macro_f1"), "CI low": r.get("ci_low"),
                         "CI high": r.get("ci_high"), "Status": r.get("status")})
    return rows


def load_validation(root: Path) -> tuple[dict, list[str]]:
    found, problems = {}, []
    for key, name in VALIDATION_FILES.items():
        path = root / name
        if not path.exists():
            continue
        try:
            data = _read_json(path)
            if not isinstance(data, dict):
                raise ReportError("not a JSON object")
            found[key] = data
        except (OSError, ValueError) as e:
            problems.append(f"{name}: {_describe(e)}")
    return found, problems


# --------------------------------------------------------------------------- #
# Folder scan
# --------------------------------------------------------------------------- #
def reports_signature(reports_dir: str | Path) -> tuple:
    """Changes whenever any JSON file under the folder is added, removed or modified."""
    root = Path(reports_dir)
    if not root.is_dir():
        return ()
    return tuple(sorted((p.relative_to(root).as_posix(), p.stat().st_mtime_ns)
                        for p in root.rglob("*.json")))


def scan_reports(reports_dir: str | Path) -> ScanResult:
    """Load everything readable; report unreadable files instead of raising."""
    root = Path(reports_dir)
    res = ScanResult()
    if not root.is_dir():
        return res

    for path in sorted(root.glob("eval_*.json")):
        try:
            res.runs.append(load_eval_report(path, root))
        except (OSError, ValueError, KeyError, TypeError) as e:
            res.problems.append(f"{_rel(path, root)}: {_describe(e)}")

    pred_dir = root / "predictions"
    if pred_dir.is_dir():
        for path in sorted(pred_dir.glob("*.json")):
            if "run_summary" in path.name or path.name == "dev_subset_ids.json":
                continue
            try:
                data = _read_json(path)
                if not (isinstance(data, dict) and "records" in data and "labels" in data):
                    continue                              # some other kind of JSON: not a run
                res.runs.append(load_prediction_run(path, root, data))
            except (OSError, ValueError, KeyError, TypeError) as e:
                res.problems.append(f"{_rel(path, root)}: {_describe(e)}")

    for path in sorted(root.glob("regression_*.json")):
        try:
            res.regressions.append({**load_regression(path), "_file": _rel(path, root)})
        except (OSError, ValueError, KeyError, TypeError) as e:
            res.problems.append(f"{_rel(path, root)}: {_describe(e)}")

    res.validation, v_problems = load_validation(root)
    res.problems += v_problems
    res.runs.sort(key=lambda r: r.timestamp or "", reverse=True)
    return res