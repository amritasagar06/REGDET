"""The fixed stratified subset used by LLM runs, CI and the gate."""
from __future__ import annotations

import random
from collections import defaultdict


def stratified_subset(rows: list[dict], n_per_class: int, seed: int) -> list[str]:
    """IDs of up to `n_per_class` rows per intent, in file order. Same input, same result."""
    by_label = defaultdict(list)
    for ex in rows:
        by_label[ex["label_name"]].append(ex["id"])
    rng = random.Random(seed)
    chosen = set()
    for name in sorted(by_label):
        ids = by_label[name]
        chosen.update(rng.sample(ids, min(n_per_class, len(ids))))
    return [ex["id"] for ex in rows if ex["id"] in chosen]
