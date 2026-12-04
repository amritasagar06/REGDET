"""REGDET Day 1 dataset tests. Run `python scripts/prepare_banking77.py` first."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data" / "banking77"
FIELDS = {"id", "text", "label", "label_name"}


def load(name):
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        pytest.fail(f"{path} missing - run: python scripts/prepare_banking77.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@pytest.fixture(scope="module")
def labels():
    with open(DATA / "labels.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def splits():
    return {n: load(n) for n in ("train", "dev", "test")}


def test_expected_files_exist():
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "labels.json",
                 "class_counts.csv", "data_card.md"):
        assert (DATA / name).exists(), name


def test_77_labels_with_stable_ids(labels):
    assert len(labels) == 77
    assert [l["id"] for l in labels] == list(range(77))
    assert len({l["name"] for l in labels}) == 77


def test_fields_and_label_range(splits, labels):
    names = {l["id"]: l["name"] for l in labels}
    for split, rows in splits.items():
        assert rows, split
        for r in rows:
            assert set(r) == FIELDS
            assert isinstance(r["text"], str) and r["text"].strip()
            assert 0 <= r["label"] < 77
            assert r["label_name"] == names[r["label"]]


def test_all_labels_present_in_every_split(splits):
    for split, rows in splits.items():
        assert {r["label"] for r in rows} == set(range(77)), split


def test_ids_unique_and_splits_disjoint(splits):
    for split, rows in splits.items():
        assert len({r["id"] for r in rows}) == len(rows), split
    train_ids = {r["id"] for r in splits["train"]}
    dev_ids = {r["id"] for r in splits["dev"]}
    test_ids = {r["id"] for r in splits["test"]}
    assert not train_ids & dev_ids
    assert not (train_ids | dev_ids) & test_ids


def test_original_sizes_preserved(splits):
    assert len(splits["train"]) + len(splits["dev"]) == 10003
    assert len(splits["test"]) == 3080
    assert all(r["id"].startswith("test-") for r in splits["test"])
    assert all(r["id"].startswith("train-") for r in splits["train"] + splits["dev"])


@pytest.mark.network
def test_same_seed_reproduces_identical_files(tmp_path):
    """Needs the HF dataset (network or local cache)."""
    from prepare_banking77 import prepare, sha256_file

    summary = prepare(tmp_path, seed=42, dev_size=0.2)
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "labels.json"):
        assert sha256_file(DATA / name) == summary["hashes"][name], name