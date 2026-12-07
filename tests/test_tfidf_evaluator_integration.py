from regdet.evaluation.metrics import compute_metrics
from regdet.systems.tfidf_baseline import TfidfBaseline, to_case_results
from regdet.taxonomy import Taxonomy

X = ["card not arrived", "where is my card", "card delivery late", "card still missing",
     "forgot my pin", "pin blocked", "pin locked", "cannot use pin"]
Y = ["card_arrival"] * 4 + ["pin_blocked"] * 4


def test_baseline_output_feeds_compute_metrics():
    tax = Taxonomy.from_names(["card_arrival", "pin_blocked", "top_up"])
    m = TfidfBaseline().fit(X, Y)
    recs = m.predict(X + [""], example_ids=[f"d-{i}" for i in range(9)], true_labels=Y + ["top_up"])
    out = compute_metrics(to_case_results(recs), tax)
    assert out["counts"]["total"] == 9
    assert out["counts"]["answered"] == 8
    assert out["counts"]["invalid_output"] == 1          # blank input counted, not dropped
    assert len(out["per_class"]) == 3
    assert len(out["confusion_matrix"]) == 3 if "confusion_matrix" in out else True

def test_baseline_dataset_hash_matches_llm_pipeline():
    from regdet.io import dataset_hash, load_dataset
    _, cases = load_dataset("data/banking77/dev.jsonl")
    assert dataset_hash(cases) == "f6510d970b60"

def test_baseline_dataset_hash_matches_llm_pipeline():
    from regdet.io import dataset_hash, load_dataset
    _, cases = load_dataset("data/banking77/dev.jsonl")
    assert dataset_hash(cases) == "f6510d970b60"
