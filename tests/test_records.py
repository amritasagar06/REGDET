import logging
from types import SimpleNamespace

import httpx
import openai

from regdet.evaluation.metrics import compute_metrics
from regdet.evaluation.regression import INVALID
from regdet.manifest import build_manifest, git_state, write_manifest
from regdet.records import PredictionRecord, to_case_results, to_prediction_set
from regdet.systems.llm_classifier import LLMClassifier, LLMPrediction, PredictionStatus
from regdet.taxonomy import Taxonomy

LABELS = ["a", "b"]


def llm(label, status, error=None):
    return LLMPrediction("t", label, PredictionStatus(status), error, 1, 12.5)


def test_llm_prediction_becomes_record():
    r = PredictionRecord.from_llm("x1", "a", llm("a", "ok"))
    assert (r.example_id, r.predicted_label, r.status, r.latency_ms) == ("x1", "a", "ok", 12.5)


def test_tfidf_blank_input_is_empty_input():
    r = PredictionRecord.from_tfidf({"example_id": "x", "true_label": "a", "predicted_label": None,
                                     "status": "invalid_input", "error": "blank"})
    assert r.status == "empty_input" and r.predicted_label is None


def test_failure_types_come_from_the_recorded_status_not_the_text():
    # Error text that the old heuristic would read as "invalid output" (it contains "json").
    recs = [PredictionRecord.from_llm("1", "a", llm(None, "api_error", "json endpoint down")),
            PredictionRecord.from_llm("2", "a", llm(None, "invalid_output", "whatever")),
            PredictionRecord.from_llm("3", "a", llm("a", "ok"))]
    counts = compute_metrics(to_case_results(recs), Taxonomy.from_names(LABELS))["counts"]
    assert counts["provider_error"] == 1 and counts["invalid_output"] == 1 and counts["correct"] == 1


def test_prediction_set_keeps_status_and_marks_failures_invalid():
    recs = [PredictionRecord.from_llm("1", "a", llm("a", "ok")),
            PredictionRecord.from_llm("2", "b", llm(None, "invalid_output"))]
    ps = to_prediction_set("run", "fp", LABELS, recs)
    assert ps.ids == ["1", "2"] and ps.y_pred == ["a", INVALID]
    assert ps.statuses == ["ok", "invalid_output"] and ps.ok == [True, False]


def test_manifest_is_complete(tmp_path):
    files = {}
    for name in ("prompt", "data", "labels"):
        f = tmp_path / f"{name}.txt"
        f.write_text(name, encoding="utf-8")
        files[name] = str(f)
    ps = to_prediction_set("run", "fp", LABELS, [PredictionRecord.from_llm("1", "a", llm("a", "ok"))])
    m = build_manifest({"model": "m", **files}, ps, "abc123")
    write_manifest(tmp_path / "out" / "manifest.json", m)
    assert (tmp_path / "out" / "manifest.json").exists()
    assert m["model"] == "m" and m["prompt_version"] == "abc123" and m["n_examples"] == 1
    assert len(m["prompt_sha256"]) == 64 and m["commit"]


def test_git_state_without_git(monkeypatch):
    monkeypatch.setattr("regdet.manifest._git", lambda *a: None)
    assert git_state() == "unknown"


def test_git_state_marks_dirty(monkeypatch):
    answers = {"rev-parse": "abc1234", "status": " M file"}
    monkeypatch.setattr("regdet.manifest._git", lambda *a: answers[a[0]])
    assert git_state() == "abc1234-dirty"


def test_retry_writes_a_warning(caplog):
    req = httpx.Request("POST", "http://x")
    calls = []

    def create(**_):
        calls.append(1)
        if len(calls) == 1:
            raise openai.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
        message = SimpleNamespace(content='{"label": "a"}')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    clf = LLMClassifier(LABELS, client, prompt_template="{labels}", sleep=lambda s: None)
    with caplog.at_level(logging.WARNING, logger="regdet"):
        pred = clf.classify("hello")
    assert pred.status is PredictionStatus.OK and pred.attempts == 2
    assert any("RateLimitError" in r.message and r.levelno == logging.WARNING for r in caplog.records)
