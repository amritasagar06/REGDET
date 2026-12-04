"""The LLM feature under test: text in -> {category} out."""
import json
from typing import Optional, Sequence

from .models import ClassifierOutput, PromptConfig
from .providers import parse_json


async def classify(provider, cfg: PromptConfig, text: str,
                   labels: Optional[Sequence[str]] = None) -> tuple[ClassifierOutput, int]:
    """Classify one text.

    If `labels` is given, the full list is appended to the system prompt and the returned category MUST
    be one of them (matched case-insensitively, returned in its canonical spelling, e.g. "Refund_not_showing_up").
    Anything else raises ValueError: an unknown label is never silently mapped to another class, the runner
    records it as an error.
    """
    system = cfg.system_prompt
    if labels is not None:
        system += ("\n\nValid intents (choose exactly one, copy the name exactly):\n"
                   + "\n".join(f"- {name}" for name in labels))
    messages = [{"role": "system", "content": system}]
    for ex in cfg.few_shot:
        shot = {"category": ex.category}
        if ex.summary:
            shot["summary"] = ex.summary
        messages.append({"role": "user", "content": ex.email})
        messages.append({"role": "assistant", "content": json.dumps(shot)})
    messages.append({"role": "user", "content": text})

    resp = await provider.chat(task="classify", model=cfg.model, messages=messages,
                               temperature=cfg.temperature, mock_noise=cfg.mock_noise)
    data = parse_json(resp.text)
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    category = str(data.get("category", "")).strip()
    if not category:
        raise ValueError("model returned no category")
    if labels is not None:
        canonical = {name.lower(): name for name in labels}
        if category.lower() not in canonical:
            raise ValueError(f"unknown category {category!r}")
        category = canonical[category.lower()]
    return ClassifierOutput(category=category, summary=str(data.get("summary", ""))), resp.tokens