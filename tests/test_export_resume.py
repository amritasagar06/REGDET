"""export_predictions.py: resume, retry of API errors, and refusal to mix configurations."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_predictions as E  # noqa: E402

from regdet.systems.llm_classifier import LLMClassifier  # noqa: E402

LABELS = ["a", "b", "c"]
DEV = [{"id": f"dev-{i}", "text": f"query {i}", "label": i % 3, "label_name": LABELS[i % 3]} for i in range(6)]
PROMPT = "Pick one:\n{labels}"


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in DEV), encoding="utf-8")
    (data / "labels.json").write_text(json.dumps([{"id": i, "name": n} for i, n in enumerate(LABELS)]))
    reports = tmp_path / "reports"
    reports.mkdir()
    tfidf = [{"example_id": r["id"], "true_label": r["label_name"], "predicted_label": r["label_name"],
              "status": "ok", "system": "tfidf"} for r in DEV]
    (reports / "tfidf.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tfidf), encoding="utf-8")
    monkeypatch.setattr(E, "DEV", data / "dev.jsonl")
    monkeypatch.setattr(E, "LABELS", data / "labels.json")
    monkeypatch.setattr(E, "TFIDF_PREDS", reports / "tfidf.jsonl")
    monkeypatch.setattr(E, "TFIDF_REPORT", reports / "none.json")
    monkeypatch.setattr(E, "OUT", reports / "predictions")
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(calls=[], fail=False, template=PROMPT, out=reports / "predictions")


def install(env, monkeypatch):
    gold = {r["text"]: r["label_name"] for r in DEV}

    def create(*, messages, **_):
        text = messages[-1]["content"].removeprefix("<customer_query>\n").removesuffix("\n</customer_query>")
        env.calls.append(text)
        if env.fail:
            raise RuntimeError("provider down")
        message = SimpleNamespace(content=json.dumps({"label": gold[text]}))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def from_env(cls, labels, **kw):
        return cls(labels, client, prompt_template=env.template, sleep=lambda s: None, max_retries=0)

    monkeypatch.setattr(LLMClassifier, "from_env", classmethod(from_env))


def export(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["export_predictions.py", "--n-per-class", "2", "--min-interval", "0", *args])
    return E.main()


def test_limit_then_resume_makes_no_repeat_calls(env, monkeypatch):
    install(env, monkeypatch)
    assert export(monkeypatch, "--limit", "2") == 0
    first = list(env.calls)
    assert len(first) == 2
    assert export(monkeypatch) == 0
    assert len(env.calls) == 6 and len(set(env.calls)) == 6    # each example asked exactly once
    summary = json.loads((env.out / "llm_dev_run_summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True and summary["n_examples"] == 6


def test_api_errors_are_retried_on_resume(env, monkeypatch):
    install(env, monkeypatch)
    env.fail = True
    assert export(monkeypatch, "--max-consecutive-errors", "100") == 0
    assert len(env.calls) == 6
    env.fail = False
    assert export(monkeypatch) == 0
    assert len(env.calls) == 12                                  # all six asked again
    saved = json.loads((env.out / "llm_dev.json").read_text(encoding="utf-8"))
    assert all(r["status"] == "ok" for r in saved["records"])


def test_outage_stops_the_run_without_exporting(env, monkeypatch):
    install(env, monkeypatch)
    env.fail = True
    assert export(monkeypatch, "--max-consecutive-errors", "3") == 4
    assert len(env.calls) == 3
    assert not (env.out / "llm_dev.json").exists()


def test_resuming_under_another_prompt_is_refused(env, monkeypatch, capsys):
    install(env, monkeypatch)
    assert export(monkeypatch, "--limit", "2") == 0
    env.template = PROMPT + "\nBe brief."
    before = len(env.calls)
    assert export(monkeypatch) == 2
    assert len(env.calls) == before
    assert "different configuration" in capsys.readouterr().err
