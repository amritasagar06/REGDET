"""Loading prompts and the BANKING77 dataset from disk."""
import hashlib
import json
from pathlib import Path

import yaml

from .models import Example, PromptConfig


def load_prompt(path: str) -> PromptConfig:
    with open(path, encoding="utf-8") as f:
        return PromptConfig(**yaml.safe_load(f))


def load_labels(dataset_path: str) -> list[str]:
    """Label names ordered by label id, read from labels.json next to the dataset file."""
    path = Path(dataset_path).parent / "labels.json"
    with open(path, encoding="utf-8") as f:
        raw = sorted(json.load(f), key=lambda item: item["id"])
    if [item["id"] for item in raw] != list(range(len(raw))):
        raise ValueError(f"{path}: label ids must be 0..{len(raw) - 1} with no gaps")
    names = [item["name"] for item in raw]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate label names")
    return names


def load_dataset(path: str) -> tuple[str, list[Example]]:
    """Load a JSONL split (for example data/banking77/dev.jsonl). Returns (dataset_version, examples)."""
    p = Path(path)
    labels = load_labels(path)
    cases: list[Example] = []
    with open(p, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                cases.append(Example(**json.loads(line)))
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"{p}:{line_no}: bad dataset row ({e})") from e
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate example ids in dataset: {sorted(dupes)[:10]}")
    for c in cases:
        if not 0 <= c.label < len(labels) or labels[c.label] != c.label_name:
            raise ValueError(f"{p}: example {c.id} has label {c.label}/{c.label_name!r} "
                             f"that does not match labels.json")
    return f"banking77-{p.stem}", cases


def dataset_hash(cases: list[Example]) -> str:
    """A short fingerprint of the dataset content. Changes if any id, text or label changes."""
    keep = ("id", "text", "label_name")
    payload = json.dumps([{k: getattr(c, k) for k in keep} for c in cases], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]