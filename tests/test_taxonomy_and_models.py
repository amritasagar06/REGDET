import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from regdet.classifier import classify
from regdet.models import (
    ClassifierOutput,
    InvalidInputError,
    PromptConfig,
    validate_input_text,
)
from regdet.taxonomy import Taxonomy, UnknownLabelError

LABELS_PATH = Path("data/banking77/labels.json")
TRAIN_PATH = Path("data/banking77/train.jsonl")
CFG = PromptConfig(version="t", timestamp="2026-01-01T00:00:00Z", system_prompt="Classify.")


class FakeProvider:
    def __init__(self, text):
        self.text, self.calls = text, 0

    async def chat(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(text=self.text, tokens=5)


@pytest.fixture
def tx() -> Taxonomy:
    return Taxonomy.from_names(["card_arrival", "card_linking", "lost_or_stolen_card"])


def run(raw, tx, text="my card has not arrived"):
    return asyncio.run(classify(FakeProvider(raw), CFG, text, tx))


# ---- classify: valid / unknown / empty / malformed ----
def test_valid_label(tx):
    out, tokens = run('{"category": "card_linking"}', tx)
    assert out.category == "card_linking" and tokens == 5


def test_unknown_label_rejected_not_mapped(tx):
    with pytest.raises(ValueError, match="unknown category"):
        run('{"category": "pizza_order"}', tx)


@pytest.mark.parametrize("raw", ["", "   ", "{}", '{"category": ""}', '{"summary": "x"}'])
def test_empty_or_missing(tx, raw):
    with pytest.raises(ValueError):
        run(raw, tx)


@pytest.mark.parametrize("raw", ["not json", "{category card_arrival}", '["card_arrival"]', '"card_arrival"'])
def test_malformed_or_wrong_shape(tx, raw):
    with pytest.raises(ValueError):
        run(raw, tx)


@pytest.mark.parametrize("raw", ['{"category": 3}', '{"category": null}', '{"category": ["card_arrival"]}'])
def test_non_string_category(tx, raw):
    with pytest.raises(ValueError):
        run(raw, tx)


def test_case_insensitive_returns_canonical(tx):
    out, _ = run('{"category": " CARD_LINKING "}', tx)
    assert out.category == "card_linking"


@pytest.mark.parametrize("label", ["card linking", "card_link", "card_linking!"])
def test_no_fuzzy_matching(tx, label):
    with pytest.raises(ValueError, match="unknown category"):
        run(json.dumps({"category": label}), tx)


@pytest.mark.parametrize("bad", ["", "   "])
def test_blank_input_rejected_before_api_call(tx, bad):
    provider = FakeProvider('{"category": "card_arrival"}')
    with pytest.raises(InvalidInputError):
        asyncio.run(classify(provider, CFG, bad, tx))
    assert provider.calls == 0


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
        out, _ = run(json.dumps({"category": name}), full_tx)
        assert out.category == name and full_tx.id_of(name) == i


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
