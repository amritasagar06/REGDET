#!/usr/bin/env python3
"""REGDET Day 1: prepare PolyAI/banking77 into reproducible JSONL splits.

Outputs (default: data/banking77/):
    train.jsonl, dev.jsonl, test.jsonl   one JSON object per line
    labels.json                          canonical label id -> name list (77 intents)
    class_counts.csv                     per-split class counts
    data_card.md                         provenance, licence, seed, hashes, checks

Design rules:
    * The original test split is exported unchanged and never used for tuning.
    * train/dev is a stratified split of the ORIGINAL train split (fixed seed).
    * Every row keeps a stable id built from its index in the ORIGINAL split
      ("train-00042" / "test-00042"), so later paired comparisons are traceable.
      Dev rows keep their original *train* ids.
    * Output is byte-for-byte deterministic for a given seed and dataset revision.

Usage:
    python scripts/prepare_banking77.py
    python scripts/prepare_banking77.py --seed 42 --dev-size 0.2 --out data/banking77
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

DATASET_ID = "PolyAI/banking77"
DATASET_URL = "https://huggingface.co/datasets/PolyAI/banking77"
LICENCE = "CC-BY-4.0"
EXPECTED_LABELS = 77
# Commit SHA of the dataset on Hugging Face; absent means "latest".
REVISION_FILE = Path(__file__).with_name("dataset_revision.txt")
DEFAULT_OUT = Path("data/banking77")
DEFAULT_SEED = 42
DEFAULT_DEV_SIZE = 0.2


def dataset_revision() -> str | None:
    if not REVISION_FILE.exists():
        return None
    return REVISION_FILE.read_text(encoding="utf-8").strip() or None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def to_records(split, prefix: str, names: list[str]) -> list[dict]:
    records = []
    for i, row in enumerate(split):
        records.append(
            {
                "id": f"{prefix}-{i:05d}",
                "text": row["text"],
                "label": int(row["label"]),
                "label_name": names[int(row["label"])],
            }
        )
    return records


def class_counts(records: list[dict]) -> Counter:
    return Counter(r["label"] for r in records)


def duplicate_report(train, dev, test) -> dict:
    def texts(rs):
        return [normalise(r["text"]) for r in rs]

    t, d, x = texts(train), texts(dev), texts(test)
    return {
        "exact_duplicates_within_train": len(t) - len(set(t)),
        "exact_duplicates_within_dev": len(d) - len(set(d)),
        "exact_duplicates_within_test": len(x) - len(set(x)),
        "texts_shared_train_dev": len(set(t) & set(d)),
        "texts_shared_train_test": len(set(t) & set(x)),
        "texts_shared_dev_test": len(set(d) & set(x)),
    }


def prepare(out_dir: Path = DEFAULT_OUT, seed: int = DEFAULT_SEED,
            dev_size: float = DEFAULT_DEV_SIZE) -> dict:
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(DATASET_ID, revision=dataset_revision())
    names = list(ds["train"].features["label"].names)
    if len(names) != EXPECTED_LABELS:
        sys.exit(f"Expected {EXPECTED_LABELS} labels, found {len(names)}")
    if set(ds.keys()) != {"train", "test"}:
        sys.exit(f"Unexpected splits: {list(ds.keys())}")

    orig_train = to_records(ds["train"], "train", names)
    test = to_records(ds["test"], "test", names)

    idx = list(range(len(orig_train)))
    y = [r["label"] for r in orig_train]
    train_idx, dev_idx = train_test_split(
        idx, test_size=dev_size, random_state=seed, stratify=y
    )
    train = [orig_train[i] for i in sorted(train_idx)]
    dev = [orig_train[i] for i in sorted(dev_idx)]

    splits = {"train": train, "dev": dev, "test": test}

    # --- integrity checks -------------------------------------------------
    for name, rs in splits.items():
        present = {r["label"] for r in rs}
        if present != set(range(EXPECTED_LABELS)):
            missing = sorted(set(range(EXPECTED_LABELS)) - present)
            sys.exit(f"{name}: missing labels {missing}")
    train_ids = {r["id"] for r in train}
    dev_ids = {r["id"] for r in dev}
    if train_ids & dev_ids:
        sys.exit("train/dev id overlap")
    if len(train) + len(dev) != len(orig_train):
        sys.exit("train+dev does not equal original train")

    # --- write files ------------------------------------------------------
    for name, rs in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rs)

    with open(out_dir / "labels.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            [{"id": i, "name": n} for i, n in enumerate(names)],
            f, ensure_ascii=False, indent=2,
        )
        f.write("\n")

    counts = {k: class_counts(v) for k, v in splits.items()}
    with open(out_dir / "class_counts.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["label_id", "label_name", "train", "dev", "test"])
        for i, n in enumerate(names):
            w.writerow([i, n, counts["train"][i], counts["dev"][i], counts["test"][i]])

    hashes = {
        p: sha256_file(out_dir / p)
        for p in ["train.jsonl", "dev.jsonl", "test.jsonl", "labels.json"]
    }
    dups = duplicate_report(train, dev, test)
    write_data_card(out_dir, ds, splits, counts, hashes, dups, seed, dev_size)

    return {"hashes": hashes, "sizes": {k: len(v) for k, v in splits.items()},
            "duplicates": dups, "n_labels": len(names)}


def write_data_card(out_dir, ds, splits, counts, hashes, dups, seed, dev_size):
    def span(c):
        vals = [c[i] for i in range(EXPECTED_LABELS)]
        return min(vals), max(vals)

    lines = [
        "# BANKING77 data card",
        "",
        f"- **Dataset:** {DATASET_ID}",
        f"- **Source:** {DATASET_URL}",
        f"- **Revision:** {dataset_revision() or 'not pinned'}",
        f"- **Licence:** {LICENCE} (attribution required: PolyAI, BANKING77)",
        f"- **Retrieval date:** {date.today().isoformat()}",
        f"- **Intents:** {EXPECTED_LABELS} (loaded dynamically from dataset metadata; see labels.json)",
        f"- **Original split sizes:** train={len(ds['train'])}, test={len(ds['test'])}",
        f"- **Split seed:** {seed} (stratified by label)",
        f"- **Dev fraction of original train:** {dev_size}",
        "",
        "## Splits used by REGDET",
        "",
        "| Split | Rows | Min / max rows per class |",
        "|---|---|---|",
    ]
    for name in ["train", "dev", "test"]:
        lo, hi = span(counts[name])
        lines.append(f"| {name} | {len(splits[name])} | {lo} / {hi} |")
    lines += [
        "",
        "- `train` + `dev` = original train split (stratified, seeded).",
        "- `test` = original test split, unchanged. Do not tune prompts or models against it.",
        "- Row ids come from the index in the ORIGINAL split (`train-NNNNN`, `test-NNNNN`); dev rows keep their original train ids.",
        "",
        "## Duplicate / leakage checks (text lower-cased, whitespace-normalised)",
        "",
    ]
    for k, v in dups.items():
        lines.append(f"- {k.replace('_', ' ')}: {v}")
    lines += ["", "## File hashes (SHA-256)", ""]
    for k, v in hashes.items():
        lines.append(f"- `{k}`: `{v}`")
    lines += [
        "",
        "Regenerate with: `python scripts/prepare_banking77.py "
        f"--seed {seed} --dev-size {dev_size}`",
        "",
    ]
    (out_dir / "data_card.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dev-size", type=float, default=DEFAULT_DEV_SIZE)
    a = p.parse_args()
    summary = prepare(a.out, a.seed, a.dev_size)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()