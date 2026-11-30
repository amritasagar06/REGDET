import asyncio

import pytest
from pydantic import ValidationError

from conftest import FailingProvider, JudgeFailsProvider
from regdet.classifier import classify
from regdet.io import load_dataset
from regdet.models import PromptConfig
from regdet.providers import MockProvider
from regdet.runner import run_eval

CFG = PromptConfig(version="t", timestamp="x", system_prompt="Reply with JSON.")


def test_classify_valid():
    out, tokens = asyncio.run(classify(MockProvider(), CFG, "I was charged twice, please refund"))
    assert out.category == "billing" and tokens > 0


def test_classify_rejects_unknown_category():
    class Weird:
        async def chat(self, **kw):
            from regdet.providers import LLMResponse
            return LLMResponse('{"category": "refunds", "summary": "x"}', 1)
    with pytest.raises(ValidationError):
        asyncio.run(classify(Weird(), CFG, "email"))


def test_run_eval_scores_every_case():
    _, cases = load_dataset("data/golden_dataset.json")
    results = asyncio.run(run_eval(MockProvider(), CFG, cases[:6], "judge", concurrency=3))
    assert len(results) == 6
    assert all(r.predicted_category is not None and r.judge_score is not None for r in results)
    assert all(isinstance(r.passed, bool) for r in results)


def test_provider_failure_is_recorded_as_error_not_as_a_wrong_answer():
    _, cases = load_dataset("data/golden_dataset.json")
    results = asyncio.run(run_eval(FailingProvider(), CFG, cases[:4], "judge"))
    assert all(r.predicted_category is None and r.error and "401" in r.error for r in results)


def test_judge_failure_does_not_change_pass_or_fail():
    _, cases = load_dataset("data/golden_dataset.json")
    with_judge = asyncio.run(run_eval(MockProvider(), CFG, cases[:6], "judge"))
    judge_down = asyncio.run(run_eval(JudgeFailsProvider(), CFG, cases[:6], "judge"))
    assert [r.passed for r in with_judge] == [r.passed for r in judge_down]
    assert all("judge failed" in (r.error or "") and r.predicted_category for r in judge_down)


def test_use_judge_false_skips_the_second_call():
    _, cases = load_dataset("data/golden_dataset.json")
    results = asyncio.run(run_eval(MockProvider(), CFG, cases[:3], "judge", use_judge=False))
    assert all(r.judge_score is None and r.error is None for r in results)
