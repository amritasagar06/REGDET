"""Record real model responses once, replay them offline.

The key is a SHA-256 of the whole request, so changing the prompt, label list, delimiter
code, model, settings or input misses the cache. Outages are never recorded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from .systems.llm_classifier import is_unusable_generation

KEY_FIELDS = ("model", "messages", "temperature", "max_tokens", "response_format")


class CacheMiss(BaseException):
    """No recording for this request. A BaseException on purpose: the classifier catches
    Exception and would otherwise report a miss as an API error."""


def request_key(request: dict) -> str:
    body = {k: request.get(k) for k in KEY_FIELDS}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


class Recordings:
    """An append-only JSONL file of responses, indexed by request key."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.entries: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry

    def add(self, key: str, content: str | None, prompt_tokens: int | None = None,
            completion_tokens: int | None = None) -> None:
        if key in self.entries:
            return
        entry = {"key": key, "content": content, "prompt_tokens": prompt_tokens,
                 "completion_tokens": completion_tokens}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")
        self.entries[key] = entry


def _response(entry: dict) -> SimpleNamespace:
    message = SimpleNamespace(content=entry["content"])
    usage = SimpleNamespace(prompt_tokens=entry["prompt_tokens"],
                            completion_tokens=entry["completion_tokens"])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class _Client:
    """Mimics client.chat.completions.create."""

    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))


class ReplayClient(_Client):
    def __init__(self, recordings: Recordings):
        super().__init__()
        self.recordings = recordings

    def create(self, **request):
        entry = self.recordings.entries.get(request_key(request))
        if entry is None:
            raise CacheMiss()
        return _response(entry)


class RecordingClient(_Client):
    def __init__(self, inner, recordings: Recordings):
        super().__init__()
        self.inner, self.recordings = inner, recordings

    def create(self, **request):
        key = request_key(request)
        if key not in self.recordings.entries:
            try:
                resp = self.inner.chat.completions.create(**request)
            except Exception as exc:
                if not is_unusable_generation(exc):
                    raise                          # outage or rate limit: never recorded
                self.recordings.add(key, None)     # the model answered badly: record that
            else:
                usage = getattr(resp, "usage", None)
                self.recordings.add(key, resp.choices[0].message.content,
                                    getattr(usage, "prompt_tokens", None),
                                    getattr(usage, "completion_tokens", None))
        return _response(self.recordings.entries[key])
