import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from regdet.models import (
    ClassifierOutput,
    InvalidInputError,
    validate_input_text,
)
from regdet.taxonomy import Taxonomy, UnknownLabelError

LABELS_PATH = Path("data/banking77/labels.json")
TRAIN_PATH = Path("data/banking77/train.jsonl")


@pytest.fixture
def tx() -> Taxonomy:
    return Taxonomy.from_names(["card_arrival", "card_linking", "lost_or_stolen_card"])


# ---- input validation ----
@pytest.mark.parametrize("bad", [None, 5, ""])
def test_validate_input_text(bad):
    with pytest.raises(InvalidInputError):
        validate_input_text(bad)


# ---- ClassifierOutput model ----
def test_model_validates_against_taxonomy_context(tx):
    ok = ClassifierOutput.model_validate({"category": "card_arrival"}, context={"taxonomy": tx})
    assert ok.category == "card_arrival"
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate({"category": "nope"}, context={"taxonomy": tx})
    with pytest.raises(ValidationError):
        ClassifierOutput.model_validate({"category": ""}, context={"taxonomy": tx})


def test_model_without_context_still_constructs():
    assert ClassifierOutput(category="anything").category == "anything"


# ---- Taxonomy ----
def test_lookup_roundtrip(tx):
    assert tx.id_of("card_linking") == 1 and tx.name_of(1) == "card_linking"
    with pytest.raises(UnknownLabelError):
        tx.id_of("nope")
    for bad_id in (-1, 3, True, "1"):
        with pytest.raises(UnknownLabelError):
            tx.name_of(bad_id)


def test_rejects_duplicates_and_empty():
    with pytest.raises(ValueError):
        Taxonomy.from_names(["a", "a"])
    with pytest.raises(ValueError):
        Taxonomy.from_names(["a", "A"])
    with pytest.raises(ValueError):
        Taxonomy.from_names([])


def test_fingerprint_is_order_sensitive(tx):
    assert tx.fingerprint != Taxonomy.from_names(reversed(tx.labels)).fingerprint


# ---- full BANKING77 taxonomy ----
@pytest.fixture(scope="module")
def full_tx() -> Taxonomy:
    assert LABELS_PATH.exists(), f"{LABELS_PATH} missing (Day 1 output)"
    return Taxonomy.from_json(LABELS_PATH)


def test_all_77_labels_recognised(full_tx):
    assert len(full_tx) == 77
    for i, name in enumerate(full_tx.labels):
        assert full_tx.validate_label(name) == name and full_tx.id_of(name) == i


def test_train_ids_and_names_match_taxonomy(full_tx):
    seen = set()
    with open(TRAIN_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert full_tx.name_of(row["label"]) == row["label_name"]
            seen.add(row["label"])
    assert seen == set(range(77))

    
def test_from_json_day1_format(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text(json.dumps([{"id": 0, "name": "a"}, {"id": 1, "name": "b"}]), encoding="utf-8")
    assert Taxonomy.from_json(p).labels == ("a", "b")
    p.write_text(json.dumps([{"id": 1, "name": "a"}, {"id": 0, "name": "b"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="ids must be"):
        Taxonomy.from_json(p)
