from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


class UnknownLabelError(ValueError):
    """Label (or label ID) is not part of the taxonomy."""


@dataclass(frozen=True)
class Taxonomy:
    """Single canonical label set. Label ID = index in `labels`."""

    labels: tuple[str, ...]
    _by_name: dict = field(init=False, repr=False, compare=False)
    _by_lower: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        labels = tuple(self.labels)
        if not labels:
            raise ValueError("Taxonomy cannot be empty")
        for name in labels:
            if not isinstance(name, str) or not name or name != name.strip():
                raise ValueError(f"Invalid label name: {name!r}")
        lowered = [n.lower() for n in labels]
        if len(set(lowered)) != len(labels):
            raise ValueError("Taxonomy contains duplicate labels (case-insensitive)")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "_by_name", {n: i for i, n in enumerate(labels)})
        object.__setattr__(self, "_by_lower", dict(zip(lowered, labels)))

    @classmethod
    def from_names(cls, names: Iterable[str]) -> Taxonomy:
        return cls(tuple(names))

    @classmethod
    def from_json(cls, path: str | Path) -> Taxonomy:
        """Accepts: ["a", "b"], {"labels": [...]}, or [{"id": 0, "name": "a"}, ...] (Day 1 format)."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data["labels"]
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list of labels")
        if data and all(isinstance(x, dict) for x in data):
            ids = [x.get("id") for x in data]
            if ids != list(range(len(data))):
                raise ValueError(f"{path}: label ids must be 0..{len(data) - 1} in order")
            data = [x["name"] for x in data]
        return cls.from_names(data)

    def __len__(self) -> int:
        return len(self.labels)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._by_name

    def id_of(self, name: str) -> int:
        if name not in self:
            raise UnknownLabelError(f"Unknown label: {name!r}")
        return self._by_name[name]

    def name_of(self, label_id: int) -> str:
        if isinstance(label_id, bool) or not isinstance(label_id, int) \
                or not 0 <= label_id < len(self.labels):
            raise UnknownLabelError(f"Unknown label ID: {label_id!r}")
        return self.labels[label_id]

    def validate_label(self, name: str) -> str:
        """Exact match only."""
        self.id_of(name)
        return name

    def canonical(self, name: str) -> str:
        """Case/whitespace-insensitive lookup returning the canonical spelling.
        Never maps to a different label; unknown raises UnknownLabelError."""
        key = name.strip().lower() if isinstance(name, str) else None
        if key is None or key not in self._by_lower:
            raise UnknownLabelError(f"Unknown label: {name!r}")
        return self._by_lower[key]

    @property
    def fingerprint(self) -> str:
        """Stable hash of the ordered labels; store it in reports (Day 3)."""
        return hashlib.sha256("\n".join(self.labels).encode("utf-8")).hexdigest()