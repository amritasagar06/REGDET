"""One record type for a single prediction, shared by every classifier.

LLM and TF-IDF outputs are converted here, once. Everything downstream (metrics, regression
detector, gate) reads the recorded `status`, so a failure is never classified by guessing
from error text.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from .evaluation.regression import INVALID, PredictionSet
from .models import CaseResult
from .systems.llm_classifier import LLMPrediction

PredictionStatusName = Literal["ok", "invalid_output", "api_error", "empty_input", "unknown"]


class PredictionRecord(BaseModel):
    example_id: str
    true_label: str
    predicted_label: str | None = None
    status: PredictionStatusName = "ok"
    error: str | None = None
    latency_ms: float | None = None

    @classmethod
    def from_llm(cls, example_id: str, true_label: str, pred: LLMPrediction) -> PredictionRecord:
        return cls(example_id=example_id, true_label=true_label, predicted_label=pred.label,
                   status=pred.status.value, error=pred.error, latency_ms=pred.latency_ms)

    @classmethod
    def from_tfidf(cls, row: dict) -> PredictionRecord:
        ok = row["status"] == "ok"
        return cls(example_id=row["example_id"], true_label=row["true_label"],
                   predicted_label=row["predicted_label"] if ok else None,
                   status="ok" if ok else "empty_input",   # the baseline only fails on blank input
                   error=None if ok else row.get("error") or "empty or invalid input",
                   latency_ms=row.get("latency_ms"))

    @property
    def answered_validly(self) -> bool:
        return self.status == "ok" and self.predicted_label is not None

    def to_case_result(self) -> CaseResult:
        return CaseResult(
            case_id=self.example_id, expected_category=self.true_label,
            predicted_category=self.predicted_label if self.answered_validly else None,
            passed=self.answered_validly and self.predicted_label == self.true_label,
            latency_ms=self.latency_ms or 0.0,
            error=None if self.answered_validly else (self.error or self.status),
            status=self.status)


def to_case_results(records: Sequence[PredictionRecord]) -> list[CaseResult]:
    return [r.to_case_result() for r in records]


def to_prediction_set(run_id: str, fingerprint: str, labels: list[str],
                      records: Sequence[PredictionRecord]) -> PredictionSet:
    ok = [r.answered_validly for r in records]
    return PredictionSet(
        run_id=run_id, dataset_fingerprint=fingerprint, labels=list(labels),
        ids=[r.example_id for r in records], y_true=[r.true_label for r in records],
        y_pred=[r.predicted_label if o and r.predicted_label else INVALID for r, o in zip(records, ok)],
        ok=ok, status=[r.status if not o else "ok" for r, o in zip(records, ok)])
