"""Chain test: dataset -> classifier -> shared records -> metrics -> detector -> dashboard numbers.

Each stage is tested elsewhere; this protects the joins between them (ids, label order,
failure counting) using the real BANKING77 subset and a fake provider."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from regdet.dashboard_data import metrics_from_predictions
from regdet.evaluation.metrics import compute_metrics
from regdet.evaluation.regression import Status, compare
from regdet.records import PredictionRecord, to_case_results, to_prediction_set
from regdet.subset import stratified_subset
from regdet.systems.llm_classifier import LLMClassifier
from regdet.systems.tfidf_baseline import TfidfBaseline
from regdet.taxonomy import Taxonomy

DATA = Path(__file__).resolve().parents[1] / "data" / "banking77"
PROMPT = (Path(__file__).resolve().parents[1] / "prompts" / "banking77_classifier.txt").read_text(encoding="utf-8")


def rows(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def world():
    taxonomy = Taxonomy.from_json(DATA / "labels.json")
    dev = rows("dev.jsonl")
    keep = set(stratified_subset(dev, 5, 42))
    return taxonomy, [r for r in dev if r["id"] in keep]


def fake_model(examples, labels, broken_share=0.0, outage=False):
    gold = {e["text"].strip(): e["label_name"] for e in examples}

    def create(*, messages, **_):
        if outage:
            raise RuntimeError("provider down")
        text = messages[-1]["content"].removeprefix("<customer_query>\n").removesuffix("\n</customer_query>")
        broken = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 16**8 < broken_share
        content = "not json" if broken else json.dumps({"label": gold[text]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)

    return LLMClassifier(labels, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
                         prompt_template=PROMPT, sleep=lambda s: None, max_retries=0)


def run(world, **kw):
    taxonomy, examples = world
    clf = fake_model(examples, list(taxonomy.labels), **kw)
    recs = [PredictionRecord.from_llm(e["id"], e["label_name"], clf.classify(e["text"])) for e in examples]
    return recs, to_prediction_set("llm", "fp", list(taxonomy.labels), recs)


def test_three_stages_agree_on_the_same_numbers(world):
    taxonomy, _ = world
    recs, ps = run(world, broken_share=0.1)
    from_metrics = compute_metrics(to_case_results(recs), taxonomy)
    from_dashboard = metrics_from_predictions(ps)
    from_detector = compare(ps, ps)
    # every intent has 5 examples, so averaging over supported intents equals averaging over all
    assert from_metrics["aggregate"]["macro_f1"] == pytest.approx(from_dashboard["aggregate"]["macro_f1"])
    assert from_metrics["aggregate"]["macro_f1"] == pytest.approx(from_detector.baseline_macro_f1)
    assert from_metrics["counts"]["invalid_output"] == ps.statuses.count("invalid_output") > 0
    assert from_metrics["counts"]["total"] == len(recs) == from_dashboard["counts"]["total"]


def test_label_order_and_ids_survive_every_stage(world):
    taxonomy, examples = world
    _, ps = run(world)
    assert ps.labels == list(taxonomy.labels)
    assert ps.ids == [e["id"] for e in examples]
    assert ps.y_true == [e["label_name"] for e in examples]


def test_llm_and_tfidf_records_are_comparable(world):
    taxonomy, examples = world
    train = rows("train.jsonl")
    model = TfidfBaseline().fit([r["text"] for r in train], [r["label_name"] for r in train])
    out = model.predict([e["text"] for e in examples], [e["id"] for e in examples],
                        [e["label_name"] for e in examples])
    tfidf = to_prediction_set("tfidf", "fp", list(taxonomy.labels), [PredictionRecord.from_tfidf(r) for r in out])
    _, llm_set = run(world)
    assert compare(tfidf, llm_set).n_examples == len(examples)   # pairing checks pass


def test_broken_model_fails_and_outage_is_inconclusive(world):
    _, good = run(world)
    _, broken = run(world, broken_share=0.4)
    _, down = run(world, outage=True)
    assert compare(good, good).status is Status.PASS
    assert compare(good, broken).status is Status.FAILED
    assert compare(good, down).status is Status.INCONCLUSIVE
