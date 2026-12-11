"""LLM providers. 'openai' makes real calls; 'mock' is a free deterministic fake (BANKING77) for tests/CI.

Both expose the same method, so the rest of the code never cares which is used.
"""
import asyncio
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass
class LLMResponse:
    text: str
    tokens: int


BACKOFF_BASE = 2.0  # seconds; tests set this tiny so retries are instant


def _backoff(attempt: int) -> float:
    """Exponential backoff (2, 4, 8, 16, 30 s...) with random jitter so retries do not synchronise."""
    return min(BACKOFF_BASE * 2 ** attempt, 30) * random.uniform(0.5, 1.5)


def parse_json(text: str) -> dict:
    """Parse model output as JSON, tolerating ```json fences and extra text around the object."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


class OpenAIProvider:
    """Talks to OpenAI OR any OpenAI-compatible service (Groq, Gemini, OpenRouter...) via OPENAI_BASE_URL."""
    name = "openai"

    def __init__(self):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Put it in .env or use --provider mock.")
        from openai import AsyncOpenAI, Timeout  # matches whichever HTTP library the SDK uses
        base = os.getenv("OPENAI_BASE_URL") or None  # empty = official OpenAI
        timeout = float(os.getenv("REQUEST_TIMEOUT") or 60)  # seconds; the SDK default is 600
        self.client = AsyncOpenAI(base_url=base, max_retries=0,  # we do our own retrying below
                                  timeout=Timeout(timeout, connect=5.0))
        self.json_mode = True  # switched off automatically if the service rejects it
        self.rpm = float(os.getenv("REQUESTS_PER_MINUTE") or 0)  # 0 = no throttling
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def _throttle(self):
        """Free tiers allow only N requests per minute; space calls out so we never exceed that."""
        if self.rpm <= 0:
            return
        async with self._lock:
            wait = self._next - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self._next = time.monotonic() + 60.0 / self.rpm

    async def chat(self, *, task, model, messages, temperature=0.0, mock_noise=0.0) -> LLMResponse:
        last = None
        for attempt in range(6):
            await self._throttle()
            kwargs = dict(model=model, messages=messages, temperature=temperature)
            used_json = self.json_mode  # remember what THIS request used (other requests may flip the flag)
            if used_json:
                kwargs["response_format"] = {"type": "json_object"}  # asks for valid JSON
            try:
                r = await self.client.chat.completions.create(**kwargs)
                text = r.choices[0].message.content or ""
                return LLMResponse(text, r.usage.total_tokens if r.usage else 0)
            except Exception as e:
                last = e
                status = getattr(e, "status_code", None)
                if status == 400 and used_json:  # service may not support JSON mode: retry without it
                    self.json_mode = False
                    continue
                if status in (400, 401, 403, 404):  # wrong key/model: retrying cannot help
                    raise
                await asyncio.sleep(_backoff(attempt))  # rate limit / network: back off (with jitter) and retry
        raise last


# ---- Mock provider: a deterministic fake "LLM" for BANKING77 ------------------------------
# It answers with the dataset's gold label (looked up by text), so it is an ORACLE: a mock run says
# nothing about real model quality, it only exercises the pipeline. With mock_noise = p it returns a
# wrong-but-valid label for about a fraction p of the texts (chosen by hashing the text, so runs are
# reproducible). This is how a "bad prompt" is simulated.
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "banking77"


@lru_cache(maxsize=1)
def _gold() -> tuple[list[str], dict[str, int]]:
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = [item["name"] for item in sorted(json.load(f), key=lambda item: item["id"])]
    lookup: dict[str, int] = {}
    for split in ("train", "dev", "test"):
        with open(DATA_DIR / f"{split}.jsonl", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    lookup[row["text"].strip()] = row["label"]
    return labels, lookup


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:12], 16)


class MockProvider:
    name = "mock"

    async def chat(self, *, task, model, messages, temperature=0.0, mock_noise=0.0) -> LLMResponse:
        await asyncio.sleep(0.005)  # pretend network latency
        content = messages[-1]["content"]
        text = json.dumps(self._classify(content, mock_noise))
        return LLMResponse(text, len(content) // 4 + len(text) // 4)

    @staticmethod
    def _classify(text: str, noise: float) -> dict:
        labels, lookup = _gold()
        text = text.strip()
        true_idx = lookup.get(text)
        if true_idx is None:  # unseen text: still deterministic
            true_idx = _h(text) % len(labels)
        idx = true_idx
        if noise > 0 and _h(text + "|noise") / 16 ** 12 < noise:
            idx = (true_idx + 1 + _h(text + "|wrong") % (len(labels) - 1)) % len(labels)
        return {"category": labels[idx]}


def get_provider(name: str):
    if name == "openai":
        return OpenAIProvider()
    if name == "mock":
        return MockProvider()
    raise ValueError(f"Unknown provider: {name}")