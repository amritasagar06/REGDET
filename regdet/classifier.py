"""The LLM feature under test: text in -> {category} out."""
import json
from typing import Optional, Sequence, Union

from .models import ClassifierOutput, PromptConfig, validate_input_text
from .providers import parse_json
from .taxonomy import Taxonomy, UnknownLabelError


def _as_taxonomy(labels: Union[Taxonomy, Sequence[str], None]) -> Optional[Taxonomy]:
    if labels is None or isinstance(labels, Taxonomy):
        return labels
    return Taxonomy.from_names(labels)


async def classify(provider, cfg: PromptConfig, text: str,
                   labels: Union[Taxonomy, Sequence[str], None] = None) -> tuple[ClassifierOutput, int]:
    """Classify one text.

    `labels` may be a Taxonomy or a list of names. When given, the full list is appended to the system
    prompt and the returned category MUST be one of them (matched case-insensitively, returned in its
    canonical spelling). Anything else raises ValueError: an unknown label is never mapped to another
    class; the runner records it as an error. Blank input raises InvalidInputError before any API call.
    """
    text = validate_input_text(text)
    taxonomy = _as_taxonomy(labels)

    system = cfg.system_prompt
    if taxonomy is not None:
        system += ("\n\nValid intents (choose exactly one, copy the name exactly):\n"
                   + "\n".join(f"- {name}" for name in taxonomy.labels))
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
    raw = data.get("category")
    if raw is not None and not isinstance(raw, str):
        raise ValueError(f"category must be a string, got {type(raw).__name__}")
    category = (raw or "").strip()
    if not category:
        raise ValueError("model returned no category")

    summary = str(data.get("summary", ""))
    if taxonomy is None:
        return ClassifierOutput(category=category, summary=summary), resp.tokens
    try:
        category = taxonomy.canonical(category)
    except UnknownLabelError:
        raise ValueError(f"unknown category {category!r}") from None
    out = ClassifierOutput.model_validate({"category": category, "summary": summary},
                                          context={"taxonomy": taxonomy})
    return out, resp.tokens