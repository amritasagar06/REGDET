import pytest

from regdet.systems.tfidf_baseline import TfidfBaseline  # ADAPT import path

TRAIN = [
    ("my card has not arrived", "card_arrival"),
    ("where is my new card", "card_arrival"),
    ("card delivery is late", "card_arrival"),
    ("card still not here", "card_arrival"),
    ("i forgot my pin", "pin_blocked"),
    ("my pin is blocked", "pin_blocked"),
    ("pin locked after wrong attempts", "pin_blocked"),
    ("cannot use my pin", "pin_blocked"),
    ("top up my account", "top_up"),
    ("how do i add money", "top_up"),
    ("add funds to my balance", "top_up"),
    ("top up failed", "top_up"),
]
X = [t for t, _ in TRAIN]
Y = [y for _, y in TRAIN]




def fitted():
    return TfidfBaseline().fit(X, Y)


def test_predict_format_and_labels():
    recs = fitted().predict(["where is my card delivery"], example_ids=["a"], true_labels=["card_arrival"])
    r = recs[0]
    assert r["example_id"] == "a" and r["status"] == "ok"
    assert r["predicted_label"] in set(Y)
    assert 0 < r["confidence"] <= 1
    assert r["input_tokens"] is None  # honest: no tokens for baseline


def test_deterministic():
    a = fitted().predict(["my pin is locked"])[0]["predicted_label"]
    b = fitted().predict(["my pin is locked"])[0]["predicted_label"]
    assert a == b == "pin_blocked"


def test_blank_input_not_guessed():
    r = fitted().predict(["", "   "])
    assert all(x["status"] == "invalid_input" and x["predicted_label"] is None for x in r)


def test_fit_validation():
    with pytest.raises(ValueError):
        TfidfBaseline().fit([], [])
    with pytest.raises(ValueError):
        TfidfBaseline().fit(["a"], ["x", "y"])
    with pytest.raises(ValueError):
        TfidfBaseline().fit(["a", "b"], ["x", "x"])


def test_predict_before_fit():
    with pytest.raises(RuntimeError):
        TfidfBaseline().predict(["hi"])


def test_only_sees_training_vocab():
    m = fitted()
    vocab = set(m.pipeline.named_steps["tfidf"].vocabulary_)
    assert "zzzunseen" not in vocab  # held-out text never enters the vocabulary
    m.predict(["zzzunseen"])
    assert "zzzunseen" not in set(m.pipeline.named_steps["tfidf"].vocabulary_)


def test_save_load_roundtrip(tmp_path):
    m = fitted()
    m.save(tmp_path)
    m2 = TfidfBaseline.load(tmp_path)
    q = ["add money please", "my pin is blocked"]
    assert [r["predicted_label"] for r in m.predict(q)] == [r["predicted_label"] for r in m2.predict(q)]
    assert m2.meta["n_train"] == len(X) and m2.meta["version"]