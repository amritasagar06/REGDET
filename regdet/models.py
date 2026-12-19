"""Typed data structures. Pydantic validates data so bad input fails loudly."""
from __future__ import annotations

from pydantic import BaseModel, ValidationInfo, field_validator

from .taxonomy import Taxonomy

# Labels are NOT hard-coded: the label set is a runtime Taxonomy loaded from
# data/banking77/labels.json. ClassifierOutput is validated against it when a
# taxonomy is passed via validation context.
Category = str


class InvalidInputError(ValueError):
    """Input text is missing, not a string, or blank."""


def validate_input_text(text: object) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InvalidInputError("Input text must be a non-empty string")
    return text


class ClassifierOutput(BaseModel):
    """The contract: what the LLM feature must return."""
    category: Category
    summary: str = ""     # BANKING77 has no reference summaries; kept optional

    @field_validator("category")
    @classmethod
    def _category_in_taxonomy(cls, value: str, info: ValidationInfo) -> str:
        taxonomy = (info.context or {}).get("taxonomy")
        if taxonomy is None:          # legacy callers without a taxonomy
            return value
        if not isinstance(taxonomy, Taxonomy):
            raise ValueError("validation context 'taxonomy' must be a Taxonomy")
        return taxonomy.validate_label(value)


class Example(BaseModel):
    """One BANKING77 evaluation example (a row of train/dev/test.jsonl)."""
    id: str               # stable id from the ORIGINAL split, e.g. "train-00042"
    text: str
    label: int            # label id, index into labels.json
    label_name: str


class CaseResult(BaseModel):
    """What happened when one test case ran."""
    case_id: str
    expected_category: str
    predicted_category: str | None = None
    predicted_summary: str = ""
    passed: bool = False
    judge_score: float | None = None  # unused since BANKING77 (no reference summaries); kept for old run files
    latency_ms: float = 0.0
    tokens: int = 0
    error: str | None = None
    status: str | None = None   # recorded outcome (see regdet.records); the error text is only a fallback


class RunRecord(BaseModel):
    """A full eval run: metadata + every case result."""
    run_id: str
    prompt_version: str
    model: str
    provider: str
    dataset_version: str
    timestamp: str
    results: list[CaseResult]
    status: str = "pass"
    dataset_hash: str = ""   # fingerprint of the dataset used (empty in older files)
    partial: bool = False    # True when only some cases were run (--limit)

    @property
    def errored(self) -> int:
        """Cases where the AI gave NO usable answer (provider error, bad JSON, invalid category)."""
        return sum(1 for r in self.results if r.predicted_category is None)

    @property
    def error_rate(self) -> float:
        return self.errored / len(self.results) if self.results else 0.0

    @property
    def pass_rate(self) -> float:
        """Share of ANSWERED cases that were correct. Errored cases are not counted as wrong."""
        answered = len(self.results) - self.errored
        return sum(r.passed for r in self.results) / answered if answered > 0 else 0.0

    @property
    def avg_judge(self) -> float:
        s = [r.judge_score for r in self.results if r.judge_score is not None]
        return sum(s) / len(s) if s else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(r.tokens for r in self.results)