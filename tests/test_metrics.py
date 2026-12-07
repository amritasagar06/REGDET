import json
import random
from pathlib import Path

import pytest

from regdet.evaluation import build_report, compute_metrics, failure_kind, save_report
from regdet.models import CaseResult, RunRecord
from regdet.taxonomy import Taxonomy

LABELS_PATH = Path("data/banking77/labels.json")


def cr(i, true, pred=None, error=None):
    return CaseResult(case_id=f"c{i}", expected_category=true, predicted_category=pred, error=error)


def make_run(results, run_id="r1"):
    return RunRecord(run_id=run_id, prompt_version="v1", model="m", provider="mock",
                     dataset_version="d1", dataset_hash="abc123", timestamp="2026-12-07T00:00:00Z",
                     results=results)


@pytest.fixture
def tx():
    return Taxonomy.from_names(["a", "b", "c"])


# Hand-computed fixture: true = a a a b b c, pred = a a b b c c
@pytest.fixture
def known(tx):
    pairs = [("a", "a"), ("a", "a"), ("a", "b"), ("b", "b"), ("b", "c"), ("c", "c")]
    return compute_metrics([cr(i, t, p) for i, (t, p) in enumerate(pairs)], tx)


def test_known_aggregate(known):
    a = known["aggregate"]
    assert a["accuracy"] == pytest.approx(4 / 6)
    assert a["macro_precision"] == pytest.approx(2 / 3)
    assert a["macro_recall"] == pytest.approx(13 / 18)
    assert a["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert a["weighted_precision"] == pytest.approx(0.75)
    assert a["weighted_recall"] == pytest.approx(4 / 6)      # weighted recall == accuracy
    assert a["weighted_f1"] == pytest.approx((0.8 * 3 + 0.5 * 2 + 2 / 3) / 6)
    assert a["error_rate"] == 0 and a["accuracy_answered"] == pytest.approx(4 / 6)


def test_known_per_class_and_matrix(known):
    pc = {p["label"]: p for p in known["per_class"]}
    assert (pc["a"]["precision"], pc["a"]["recall"], pc["a"]["f1"]) == pytest.approx((1.0, 2 / 3, 0.8))
    assert (pc["b"]["precision"], pc["b"]["recall"], pc["b"]["f1"]) == pytest.approx((0.5, 0.5, 0.5))
    assert (pc["c"]["precision"], pc["c"]["recall"], pc["c"]["f1"]) == pytest.approx((0.5, 1.0, 2 / 3))
    assert [pc[k]["support"] for k in "abc"] == [3, 2, 1]
    assert known["confusion_matrix"]["matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert known["confusion_matrix"]["labels"] == ["a", "b", "c"]


def test_failures_stay_in_denominator_and_are_separate(tx):
    results = [
        cr(0, "a", "a"),
        cr(1, "a", None, error="401 Invalid API Key"),          # provider error
        cr(2, "b", "b"),
        cr(3, "b", None, error="unknown category 'x'"),          # invalid output
        cr(4, "c", "not_a_label"),                               # answered, label outside taxonomy
    ]
    m = compute_metrics(results, tx)
    assert m["counts"] == {"total": 5, "answered": 2, "correct": 2,
                           "invalid_output": 2, "provider_error": 1, "unknown_failure": 0}
    assert m["aggregate"]["accuracy"] == pytest.approx(0.4)
    assert m["aggregate"]["accuracy_answered"] == pytest.approx(1.0)
    assert m["aggregate"]["error_rate"] == pytest.approx(0.6)
    assert m["confusion_matrix"]["matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]
    assert m["confusion_matrix"]["unanswered_per_class"] == [1, 1, 1]
    pc = {p["label"]: p for p in m["per_class"]}
    assert pc["a"]["recall"] == pytest.approx(0.5) and pc["a"]["fn"] == 1
    assert pc["c"]["recall"] == 0 and pc["c"]["precision"] == 0 and pc["c"]["f1"] == 0


@pytest.mark.parametrize("error,kind", [
    ("unknown category 'refunds'", "invalid_output"),
    ("model returned no category", "invalid_output"),
    ("model output is not a JSON object", "invalid_output"),
    ("401 Invalid API Key", "provider_error"),
    ("Timeout after 30s", "provider_error"),
    (None, "unknown_failure"),
    ("", "unknown_failure"),
])
def test_failure_kind(error, kind):
    assert failure_kind(error) == kind


def test_unknown_expected_label_raises(tx):
    with pytest.raises(ValueError, match="not in the taxonomy"):
        compute_metrics([cr(0, "billing", "a")], tx)


def test_empty_results_raise(tx):
    with pytest.raises(ValueError, match="No results"):
        compute_metrics([], tx)


def test_subset_macro_ignores_absent_classes(tx):
    m = compute_metrics([cr(0, "a", "a"), cr(1, "b", "b")], tx)   # class c absent
    assert m["aggregate"]["macro_f1"] == pytest.approx(1.0)
    assert m["aggregate"]["n_classes_with_support"] == 2


# ---- full 77-label taxonomy ----
@pytest.fixture(scope="module")
def full_tx():
    return Taxonomy.from_json(LABELS_PATH)


def test_77_labels_dimensions_and_order(full_tx):
    results = [cr(i, name, name) for i, name in enumerate(full_tx.labels)]
    m = compute_metrics(results, full_tx)
    cm = m["confusion_matrix"]
    assert len(cm["matrix"]) == 77 and all(len(row) == 77 for row in cm["matrix"])
    assert cm["labels"] == list(full_tx.labels)
    assert [p["label"] for p in m["per_class"]] == list(full_tx.labels)
    assert [p["id"] for p in m["per_class"]] == list(range(77))
    assert all(cm["matrix"][i][i] == 1 for i in range(77))
    assert m["aggregate"]["macro_f1"] == pytest.approx(1.0)
    assert m["aggregate"]["accuracy"] == 1.0


# ---- cross-check against scikit-learn (skipped if not installed) ----
def test_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = random.Random(0)
    labels = [f"l{i}" for i in range(8)]
    tx8 = Taxonomy.from_names(labels)
    results, y_true, y_pred = [], [], []
    for i in range(400):
        t = rng.choice(labels[:7])                 # l7 is never a true label
        r = rng.random()
        if r < 0.1:
            p, sk_p = None, "__none__"
        else:
            p = t if r < 0.6 else rng.choice(labels)
            sk_p = p
        results.append(cr(i, t, p, error="boom" if p is None else None))
        y_true.append(t)
        y_pred.append(sk_p)
    m = compute_metrics(results, tx8)
    present = sorted(set(y_true))
    for avg in ("macro", "weighted"):
        p, r, f, _ = sk.precision_recall_fscore_support(
            y_true, y_pred, labels=present, average=avg, zero_division=0)
        agg = m["aggregate"]
        assert agg[f"{avg}_precision"] == pytest.approx(p)
        assert agg[f"{avg}_recall"] == pytest.approx(r)
        assert agg[f"{avg}_f1"] == pytest.approx(f)
    assert m["aggregate"]["accuracy"] == pytest.approx(sk.accuracy_score(y_true, y_pred))
    p, r, f, s = sk.precision_recall_fscore_support(
        y_true, y_pred, labels=present, average=None, zero_division=0)
    pc = {c["label"]: c for c in m["per_class"]}
    for lab, pi, ri, fi, si in zip(present, p, r, f, s):
        assert (pc[lab]["precision"], pc[lab]["recall"], pc[lab]["f1"], pc[lab]["support"]) == \
            pytest.approx((pi, ri, fi, si))


# ---- report ----
def test_report_fields_and_roundtrip(tx, tmp_path):
    run = make_run([cr(0, "a", "a"), cr(1, "b", "c"), cr(2, "c", None, error="timeout")])
    report = build_report(run, tx, "dev")
    assert report["dataset"] == {"name": "PolyAI/banking77", "split": "dev", "version": "d1",
                                 "hash": "abc123", "taxonomy_fingerprint": tx.fingerprint,
                                 "num_labels": 3}
    assert report["run"]["run_id"] == "r1" and report["run"]["prompt_version"] == "v1"
    assert report["run"]["model"] == "m" and report["created_at"]
    path = save_report(report, tmp_path)
    assert path.name == "eval_r1.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report     # compact matrix rows still valid JSON


def test_report_covers_all_77_labels(full_tx, tmp_path):
    run = make_run([cr(i, n, n) for i, n in enumerate(full_tx.labels)])
    data = json.loads(save_report(build_report(run, full_tx, "dev"), tmp_path).read_text(encoding="utf-8"))
    assert len(data["per_class"]) == 77
    assert len(data["confusion_matrix"]["matrix"]) == 77