"""LLM intent classifier with validated output, bounded retries, honest error states."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

import openai

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"  # override with REGDET_MODEL; check Groq's current model list
DEFAULT_PROMPT_PATH = Path("prompts/banking77_classifier.txt")


class PredictionStatus(str, Enum):
    OK = "ok"                        # valid label returned (may still be wrong)
    INVALID_OUTPUT = "invalid_output"  # model answered, answer unusable/unknown label
    API_ERROR = "api_error"          # provider failure after bounded retries
    EMPTY_INPUT = "empty_input"      # nothing to classify; no API call made


@dataclass
class LLMPrediction:
    text: str
    label: str | None
    status: PredictionStatus
    error: str | None = None
    attempts: int = 0
    latency_ms: float | None = None       # last model call
    prompt_tokens: int | None = None      # None = provider did not report
    completion_tokens: int | None = None
    raw_response: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


class InvalidOutput(ValueError):
    pass


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_TAG = re.compile(r"</?\s*customer_query\s*>", re.IGNORECASE)


def parse_label(content: str | None, valid_labels: set[str]) -> str:
    """Strict parse: JSON object with a string 'label' that exactly matches a valid label."""
    if content is None or not content.strip():
        raise InvalidOutput("empty response")
    try:
        data = json.loads(_FENCE.sub("", content))
    except json.JSONDecodeError as exc:
        raise InvalidOutput(f"malformed JSON: {exc.msg}") from exc
    if not isinstance(data, dict) or "label" not in data:
        raise InvalidOutput("missing 'label' field")
    label = data["label"]
    if not isinstance(label, str):
        raise InvalidOutput("'label' is not a string")
    if label not in valid_labels:
        raise InvalidOutput(f"unknown label: {label[:80]!r}")
    return label


def is_transient(exc: Exception) -> bool:
    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError)):  # incl. timeouts
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


def is_unusable_generation(exc: Exception) -> bool:
    """Provider rejected the model's own output as not valid JSON (HTTP 400). The model
    answered badly; this is a model-output failure, not a provider outage."""
    msg = str(exc).lower()
    return isinstance(exc, openai.BadRequestError) and "failed to" in msg and "json" in msg


def load_prompt_template(path: Path = DEFAULT_PROMPT_PATH) -> str:
    return Path(path).read_text(encoding="utf-8")


def client_from_env() -> openai.OpenAI:
    """The real provider client, configured from the environment."""
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY (or GROQ_API_KEY) in the environment or .env")
    return openai.OpenAI(
        api_key=key,
        base_url=(
            os.environ.get("REGDET_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL
        ),
        max_retries=0,  # we own retry logic so attempts are counted and bounded
    )


class LLMClassifier:
    def __init__(
        self,
        labels: Sequence[str],
        client,
        model: str = DEFAULT_MODEL,
        prompt_template: str | None = None,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 30.0,
        timeout_s: float = 30.0,
        max_tokens: int = 512,  # reasoning models spend hidden tokens before the JSON answer
        min_interval_s: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
        json_mode: bool = True,
    ):
        if not labels:
            raise ValueError("labels must not be empty")
        self.labels = list(labels)
        self._valid = set(self.labels)
        self._client = client
        self.model = model
        template = prompt_template if prompt_template is not None else load_prompt_template()
        self._system_prompt = template.replace("{labels}", "\n".join(f"- {l}" for l in self.labels))
        self.prompt_version = hashlib.sha256(template.encode("utf-8")).hexdigest()[:8]
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._last_call = 0.0
        self.json_mode = json_mode

    @classmethod
    def from_env(cls, labels: Sequence[str], **kwargs) -> LLMClassifier:
        client = client_from_env()
        kwargs.setdefault("model", os.environ.get("REGDET_MODEL", DEFAULT_MODEL))
        return cls(labels, client, **kwargs)

    # ---- internals -------------------------------------------------------
    def _backoff(self, attempt: int) -> float:
        return min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1)) + random.uniform(0, 0.25)

    def _throttle(self) -> None:
        if self.min_interval_s > 0:
            wait = self.min_interval_s - (time.monotonic() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        self._last_call = time.monotonic()

    def _messages(self, text: str) -> list[dict]:
        safe = _TAG.sub("[removed]", text.strip())  # user cannot close/open our delimiter
        return [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"<customer_query>\n{safe}\n</customer_query>"},
        ]

    # ---- public API ------------------------------------------------------
    def classify(self, text: str) -> LLMPrediction:
        """Never raises. Every outcome is an LLMPrediction with an explicit status."""
        if not isinstance(text, str) or not text.strip():
            return LLMPrediction(str(text or ""), None, PredictionStatus.EMPTY_INPUT, "empty input")

        attempts, resp, latency = 0, None, None
        while True:
            attempts += 1
            self._throttle()
            t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=self._messages(text),
                    temperature=0,
                    max_tokens=self.max_tokens,
                    **({"response_format": {"type": "json_object"}} if self.json_mode else {}),
                    timeout=self.timeout_s,
                )
                latency = (time.perf_counter() - t0) * 1000
                break
            except Exception as exc:  # noqa: BLE001 - boundary: must not crash a run
                latency = (time.perf_counter() - t0) * 1000
                if is_transient(exc) and attempts <= self.max_retries:
                    delay = self._backoff(attempts)
                    log.warning("transient %s (attempt %d of %d); retrying in %.1fs",
                                type(exc).__name__, attempts, self.max_retries + 1, delay)
                    self._sleep(delay)
                    continue
                if is_unusable_generation(exc):
                    body = getattr(exc, "body", None)
                    return LLMPrediction(
                        text, None, PredictionStatus.INVALID_OUTPUT,
                        f"{type(exc).__name__}: {str(exc)[:200]}", attempts, latency,
                        None, None, str(body)[:1000] if body else None,
                    )
                return LLMPrediction(
                    text, None, PredictionStatus.API_ERROR,
                    f"{type(exc).__name__}: {str(exc)[:200]}", attempts, latency,
                )

        usage = getattr(resp, "usage", None)
        ptok = getattr(usage, "prompt_tokens", None)
        ctok = getattr(usage, "completion_tokens", None)
        content = None
        try:
            content = resp.choices[0].message.content
            label = parse_label(content, self._valid)
        except (InvalidOutput, IndexError, AttributeError, TypeError) as exc:
            # permanent: no retry, no guessing
            return LLMPrediction(
                text, None, PredictionStatus.INVALID_OUTPUT, str(exc), attempts,
                latency, ptok, ctok, content,
            )
        return LLMPrediction(text, label, PredictionStatus.OK, None, attempts, latency, ptok, ctok, content)

    def classify_batch(self, texts: Sequence[str], on_progress: Callable[[int, int], None] | None = None
                       ) -> list[LLMPrediction]:
        out = []
        for i, t in enumerate(texts, 1):
            out.append(self.classify(t))
            if on_progress:
                on_progress(i, len(texts))
        return out


def status_counts(preds: Sequence[LLMPrediction]) -> dict:
    c = Counter(p.status.value for p in preds)
    c["total_retries"] = sum(max(p.attempts - 1, 0) for p in preds)
    return dict(c)