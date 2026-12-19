"""Evaluation metrics for multi-class intent classification.

Rules:
- Every example counts in the denominator. A failed/invalid prediction is WRONG (it lowers recall
  of the true class) but is never silently dropped.
- Failed predictions are tracked separately: invalid_output (bad JSON, unknown label, ...),
  provider_error (API/network failures) and unknown_failure.
- Macro averages are over classes that appear in the reference labels (support > 0).
- Confusion matrix: rows = true label, columns = predicted label, both in taxonomy order.
  Unanswered examples are NOT in the matrix; see `unanswered_per_class`.
"""
from __future__ import annotations

from collections.abc import Sequence

from ..models import CaseResult
from ..taxonomy import Taxonomy

# Substrings (lowercase) of CaseResult.error that mean "the model answered, but unusably".
# Everything else with no prediction is treated as a provider error.
# Fallback only: records now carry a status (see failure_kind).
_INVALID_OUTPUT_MARKERS = (
    "unknown category", "no category", "not a json object", "must be a string", "json",
)


# Recorded statuses (regdet.records) -> failure kind. A blank input produced no usable answer
# but is not the provider's fault, so it is counted with invalid output.
_KIND_BY_STATUS = {"invalid_output": "invalid_output", "empty_input": "invalid_output",
                   "api_error": "provider_error", "unknown": "unknown_failure"}


def failure_kind(error: str | None, status: str | None = None) -> str:
    """Classify a failed prediction: 'invalid_output', 'provider_error' or 'unknown_failure'.

    A recorded status decides. Only records without one fall back to reading the error text."""
    if status in _KIND_BY_STATUS:
        return _KIND_BY_STATUS[status]
    if not error:
        return "unknown_failure"
    low = error.lower()
    if any(m in low for m in _INVALID_OUTPUT_MARKERS):
        return "invalid_output"
    return "provider_error"


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def compute_metrics(results: Sequence[CaseResult], taxonomy: Taxonomy) -> dict:
    """Return counts, aggregate metrics, per-class metrics and the confusion matrix (JSON-ready)."""
    n = len(taxonomy)
    index = {name: i for i, name in enumerate(taxonomy.labels)}
    matrix = [[0] * n for _ in range(n)]
    unanswered = [0] * n
    counts = {"total": 0, "answered": 0, "correct": 0,
              "invalid_output": 0, "provider_error": 0, "unknown_failure": 0}

    for r in results:
        if r.expected_category not in index:
            raise ValueError(
                f"Case {r.case_id}: expected label {r.expected_category!r} is not in the taxonomy "
                "(run from an older, pre-BANKING77 dataset?)")
        t = index[r.expected_category]
        counts["total"] += 1
        pred = r.predicted_category
        if pred is None:
            unanswered[t] += 1
            counts[failure_kind(r.error, r.status)] += 1
        elif pred not in index:               # answered, but not a valid taxonomy label
            unanswered[t] += 1
            counts["invalid_output"] += 1
        else:
            p = index[pred]
            matrix[t][p] += 1
            counts["answered"] += 1
            if p == t:
                counts["correct"] += 1

    total = counts["total"]
    if total == 0:
        raise ValueError("No results to evaluate")

    col_sums = [sum(col) for col in zip(*matrix)]
    per_class = []
    for i, label in enumerate(taxonomy.labels):
        tp = matrix[i][i]
        support = sum(matrix[i]) + unanswered[i]
        fp = col_sums[i] - tp
        fn = support - tp                      # includes unanswered examples
        precision = _div(tp, tp + fp)
        recall = _div(tp, support)
        per_class.append({
            "label": label, "id": i,
            "precision": precision, "recall": recall, "f1": _f1(precision, recall),
            "support": support, "tp": tp, "fp": fp, "fn": fn, "unanswered": unanswered[i],
        })

    present = [c for c in per_class if c["support"] > 0]

    def macro(key: str) -> float:
        return sum(c[key] for c in present) / len(present)

    def weighted(key: str) -> float:
        return sum(c[key] * c["support"] for c in present) / total

    aggregate = {
        "accuracy": counts["correct"] / total,                         # all examples in denominator
        "accuracy_answered": (counts["correct"] / counts["answered"]) if counts["answered"] else None,
        "error_rate": (total - counts["answered"]) / total,
        "macro_precision": macro("precision"),
        "macro_recall": macro("recall"),
        "macro_f1": macro("f1"),
        "weighted_precision": weighted("precision"),
        "weighted_recall": weighted("recall"),
        "weighted_f1": weighted("f1"),
        "n_classes_with_support": len(present),
    }
    return {
        "counts": counts,
        "aggregate": aggregate,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(taxonomy.labels),
            "matrix": matrix,
            "unanswered_per_class": unanswered,
        },
    }