import asyncio
import time

import pytest

from regdet.providers import OpenAIProvider, parse_json


# ---------- parse_json ----------
def test_parse_json_plain():
    assert parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_fenced():
    assert parse_json('```json\n{"category": "billing"}\n```') == {"category": "billing"}


def test_parse_json_with_extra_words():
    assert parse_json('Sure! Here you go: {"score": 4} Hope that helps.') == {"score": 4}


def test_parse_json_invalid_raises():
    with pytest.raises(Exception):
        parse_json("no json here at all")


# ---------- OpenAIProvider against a fake HTTP server ----------
def _chat(provider, task="classify"):
    return asyncio.run(provider.chat(task=task, model="m", messages=[
        {"role": "system", "content": "s"}, {"role": "user", "content": "I was charged twice, refund please"}]))


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        OpenAIProvider()


def test_success_returns_text_and_tokens(fake_llm):
    r = _chat(OpenAIProvider())
    assert '"category"' in r.text and r.tokens == 15
    assert len(fake_llm.requests) == 1


def test_401_is_not_retried(fake_llm):
    fake_llm.script = [401, 401, 401]
    with pytest.raises(Exception):
        _chat(OpenAIProvider())
    assert len(fake_llm.requests) == 1  # a wrong key cannot be fixed by retrying


def test_429_is_retried_until_success(fake_llm):
    fake_llm.script = [429, 429]
    r = _chat(OpenAIProvider())
    assert "category" in r.text
    assert len(fake_llm.requests) == 3  # two failures, then success


def test_gives_up_after_six_attempts(fake_llm):
    fake_llm.script = [500] * 20
    with pytest.raises(Exception):
        _chat(OpenAIProvider())
    assert len(fake_llm.requests) == 6


def test_json_mode_fallback(fake_llm):
    fake_llm.reject_json_mode = True
    p = OpenAIProvider()
    r = _chat(p)
    assert "category" in r.text
    assert p.json_mode is False                      # switched off after the 400
    assert "response_format" in fake_llm.requests[0][1]
    assert "response_format" not in fake_llm.requests[1][1]


def test_throttle_spaces_requests(fake_llm, monkeypatch):
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "600")  # one request every 0.1 s
    p = OpenAIProvider()

    async def go():
        await asyncio.gather(*[p.chat(task="classify", model="m", messages=[{"role": "user", "content": "x"}])
                               for _ in range(4)])
    asyncio.run(go())
    times = sorted(t for t, _ in fake_llm.requests)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert min(gaps) >= 0.07


def test_request_timeout_is_enforced(fake_llm, monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT", "0.3")
    fake_llm.delay = 1.5
    start = time.monotonic()
    with pytest.raises(Exception):
        _chat(OpenAIProvider())
    assert time.monotonic() - start < 20  # far below the SDK default of 600 s per request
