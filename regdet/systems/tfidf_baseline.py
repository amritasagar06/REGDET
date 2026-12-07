"""TF-IDF + Logistic Regression baseline (Day 4).

Fit only on the training split. Predictions use the same record shape the
evaluator expects (see `Prediction` keys below).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Sequence

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASELINE_VERSION = "tfidf-logreg-v1"


@dataclass(frozen=True)
class BaselineConfig:
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    min_df: int = 1
    C: float = 10.0
    max_iter: int = 1000
    seed: int = 42


class TfidfBaseline:
    def __init__(self, config: BaselineConfig | None = None):
        self.config = config or BaselineConfig()
        self.pipeline: Pipeline | None = None
        self.meta: dict = {}

    # ---- training -------------------------------------------------------
    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        train_fingerprint: str | None = None,
    ) -> "TfidfBaseline":
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("training data is empty")
        if len(set(labels)) < 2:
            raise ValueError("need at least 2 classes to train")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("training texts must be non-empty strings")

        c = self.config
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=tuple(c.ngram_range),
                        sublinear_tf=c.sublinear_tf,
                        min_df=c.min_df,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c.C, max_iter=c.max_iter, random_state=c.seed
                    ),
                ),
            ]
        )
        self.pipeline.fit(list(texts), list(labels))
        self.meta = {
            "version": BASELINE_VERSION,
            "config": asdict(c),
            "sklearn_version": sklearn.__version__,
            "n_train": len(texts),
            "n_classes": len(self.pipeline.classes_),
            "train_fingerprint": train_fingerprint,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        return self

    # ---- inference ------------------------------------------------------
    def predict(
        self,
        texts: Sequence[str],
        example_ids: Sequence[str] | None = None,
        true_labels: Sequence[str] | None = None,
    ) -> list[dict]:
        """Return one record per input, in order. Blank/invalid inputs are
        marked status='invalid_input' with predicted_label=None (never guessed)."""
        if self.pipeline is None:
            raise RuntimeError("model is not fitted")
        n = len(texts)
        ids = list(example_ids) if example_ids is not None else [str(i) for i in range(n)]
        truth = list(true_labels) if true_labels is not None else [None] * n

        valid_idx = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        t0 = perf_counter()
        proba = (
            self.pipeline.predict_proba([texts[i] for i in valid_idx])
            if valid_idx
            else []
        )
        per_item_ms = ((perf_counter() - t0) * 1000 / len(valid_idx)) if valid_idx else 0.0
        classes = self.pipeline.classes_

        out: list[dict] = [
            {
                "example_id": ids[i],
                "text": texts[i],
                "true_label": truth[i],
                "predicted_label": None,
                "status": "invalid_input",
                "error": "empty or non-string text",
                "confidence": None,
                "latency_ms": None,
                "input_tokens": None,   # not applicable to the baseline
                "output_tokens": None,
                "cost_usd": 0.0,
                "system": BASELINE_VERSION,
            }
            for i in range(n)
        ]
        for row, i in enumerate(valid_idx):
            j = int(proba[row].argmax())
            out[i].update(
                predicted_label=str(classes[j]),
                status="ok",
                error=None,
                confidence=float(proba[row][j]),
                latency_ms=per_item_ms,  # batch average, not per-request timing
            )
        return out

    # ---- persistence ----------------------------------------------------
    def save(self, out_dir: str | Path) -> None:
        if self.pipeline is None:
            raise RuntimeError("model is not fitted")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, out / "model.joblib")
        (out / "config.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, in_dir: str | Path) -> "TfidfBaseline":
        d = Path(in_dir)
        meta = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cfg = dict(meta["config"])
        cfg["ngram_range"] = tuple(cfg["ngram_range"])
        obj = cls(BaselineConfig(**cfg))
        obj.pipeline = joblib.load(d / "model.joblib")
        obj.meta = meta
        return obj

from ..models import CaseResult  # noqa: E402


def to_case_results(records: list[dict]) -> list[CaseResult]:
    """Convert baseline predictions to the evaluator's CaseResult format."""
    out = []
    for r in records:
        ok = r["status"] == "ok"
        out.append(
            CaseResult(
                case_id=r["example_id"],
                expected_category=r["true_label"],
                predicted_category=r["predicted_label"],
                passed=ok and r["predicted_label"] == r["true_label"],
                latency_ms=r["latency_ms"] or 0.0,
                tokens=0,
                error=None if ok else "no category: empty or invalid input",
            )
        )
    return out
