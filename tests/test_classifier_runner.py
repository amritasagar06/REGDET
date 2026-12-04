import asyncio

import pytest

from conftest import FailingProvider
from regdet.classifier import classify
from regdet.io import load_dataset, load_labels
from regdet.models import PromptConfig
from regdet.providers import LLMResponse, MockProvider
from regdet.runner import run_eval

DEV = "data/banking77/dev.jsonl"
_, CASES = load_dataset(DEV)
LABELS = load_labels(DEV)
CFG = PromptConfig(version="t", timestamp="x", system_prompt="Reply with JSON.")


class Scripted:
    """Provider that always returns the given raw text."""
    name = "scripted"

    def __init__(self, text):
        self.text = text

    async def chat(self, **kw):
        return LLMResponse(self.text, 1)


def test_dataset_loads_with_77_labels():
    assert len(LABELS) == 77 and len(CASES) > 1000


def test_classify_valid():
    case = CASES[0]
    out, tokens = asyncio.run(classify(MockProvider(), CFG, case.text, LABELS))
    assert out.category == case.label_name and tokens > 0


def test_classify_rejects_unknown_category():
    with pytest.raises(ValueError, match="unknown category"):
        asyncio.run(classify(Scripted('{"category": "refunds"}'), CFG, "text", LABELS))


def test_classify_rejects_empty_category():
    with pytest.raises(ValueError, match="no category"):
        asyncio.run(classify(Scripted('{"category": ""}'), CFG, "text", LABELS))


def test_run_eval_scores_every_case():
    results = asyncio.run(run_eval(MockProvider(), CFG, CASES[:6], LABELS, concurrency=3))
    assert len(results) == 6
    assert all(r.predicted_category is not None for r in results)
    assert all(isinstance(r.passed, bool) for r in results)


def test_provider_failure_is_recorded_as_error_not_as_a_wrong_answer():
    results = asyncio.run(run_eval(FailingProvider(), CFG, CASES[:4], LABELS))
    assert all(r.predicted_category is None and r.error and "401" in r.error for r in results)


def test_unknown_label_is_an_error_not_a_wrong_answer():
    results = asyncio.run(run_eval(Scripted('{"category": "refunds"}'), CFG, CASES[:4], LABELS))
    assert all(r.predicted_category is None and "unknown category" in r.error and not r.passed
               for r in results)


def test_mock_noise_lowers_pass_rate_reproducibly():
    subset = CASES[:200]
    clean = asyncio.run(run_eval(MockProvider(), CFG, subset, LABELS))
    noisy_cfg = CFG.model_copy(update={"mock_noise": 0.5})
    noisy_a = asyncio.run(run_eval(MockProvider(), noisy_cfg, subset, LABELS))
    noisy_b = asyncio.run(run_eval(MockProvider(), noisy_cfg, subset, LABELS))
    rate = lambda rs: sum(r.passed for r in rs) / len(rs)  # noqa: E731
    assert rate(clean) >= 0.95
    assert rate(noisy_a) < 0.75
    assert [r.predicted_category for r in noisy_a] == [r.predicted_category for r in noisy_b]


def test_every_label_matches_case_insensitively_and_returns_canonical_spelling():
    for label in LABELS:
        out, _ = asyncio.run(classify(Scripted(f'{{"category": "{label.upper()}"}}'), CFG, "text", LABELS))
        assert out.category == label


def test_all_labels_are_listed_in_the_system_prompt():
    seen = {}

    class Spy(Scripted):
        async def chat(self, **kw):
            seen["system"] = kw["messages"][0]["content"]
            return await super().chat(**kw)

    asyncio.run(classify(Spy('{"category": "%s"}' % LABELS[0]), CFG, "text", LABELS))
    assert all(f"- {label}" in seen["system"] for label in LABELS)