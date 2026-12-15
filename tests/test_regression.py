from dataclasses import replace

import pytest
from sklearn.metrics import f1_score

from regdet.evaluation.regression import (INVALID, PairingError, PredictionSet, RegressionConfig,
                                          Status, compare)
from regdet.evaluation.simulation import (degrade_intents, degrade_random, symmetric_noise,
                                          synthetic_predictions)

CFG = RegressionConfig(n_bootstrap=300)


@pytest.fixture(scope="module")
def base():
    return synthetic_predictions(n=3080, k=77, accuracy=0.85, seed=1)


def test_macro_f1_matches_sklearn_with_invalid_outputs(base):
    cand = replace(base, run_id="c", y_pred=list(base.y_pred), ok=list(base.ok))
    for i in range(0, 300, 3):
        cand.y_pred[i], cand.ok[i] = INVALID, False
    r = compare(base, cand, CFG)
    exp_b = f1_score(base.y_true, base.y_pred, labels=base.labels, average="macro", zero_division=0)
    exp_c = f1_score(cand.y_true, cand.y_pred, labels=base.labels, average="macro", zero_division=0)
    assert r.baseline_macro_f1 == pytest.approx(exp_b)
    assert r.candidate_macro_f1 == pytest.approx(exp_c)


def test_identical_is_pass_with_zero_delta(base):
    r = compare(base, replace(base, run_id="same"), CFG)
    assert r.status == Status.PASS
    assert r.delta_macro_f1 == 0 and r.ci_low == 0 and r.ci_high == 0
    assert r.mcnemar_p == 1.0


def test_symmetric_noise_never_fails(base):
    for seed in range(5):
        r = compare(base, symmetric_noise(base, 0.01, seed), CFG)
        assert r.status != Status.FAILED
        assert abs(r.delta_macro_f1) < 0.01


def test_severe_random_degradation_fails(base):
    for seed in range(5):
        r = compare(base, degrade_random(base, 0.10, seed), CFG)
        assert r.status == Status.FAILED
        assert r.ci_high < 0


def test_improvement_passes(base):
    worse = degrade_random(base, 0.10, 0)
    r = compare(worse, base, CFG)
    assert r.status == Status.PASS and r.delta_macro_f1 > 0


def test_targeted_degradation_flags_per_class(base):
    intents = base.labels[:5]
    r = compare(base, degrade_intents(base, intents, 0.9, 0), CFG)
    flagged = {x["label"] for x in r.per_class_regressions}
    assert flagged and flagged <= set(intents)


def test_invalid_outputs_count_as_wrong_not_dropped(base):
    cand = replace(base, run_id="c", y_pred=list(base.y_pred), ok=list(base.ok))
    for i in range(0, 3080, 10):           # ~10% invalid
        cand.y_pred[i], cand.ok[i] = INVALID, False
    r = compare(base, cand, replace(CFG, max_failure_rate=0.5))
    assert r.n_examples == 3080
    assert r.delta_macro_f1 < 0


def test_high_failure_rate_is_inconclusive_not_failed(base):
    cand = replace(base, run_id="c", y_pred=[INVALID] * 3080, ok=[False] * 3080)
    r = compare(base, cand, CFG)
    assert r.status == Status.INCONCLUSIVE and "error rate" in r.reason


def test_too_few_examples_is_inconclusive():
    small = synthetic_predictions(n=100, k=10, seed=2)
    assert compare(small, replace(small, run_id="x"), CFG).status == Status.INCONCLUSIVE


def test_pairing_errors(base):
    with pytest.raises(PairingError):
        compare(base, replace(base, dataset_fingerprint="other"), CFG)
    with pytest.raises(PairingError):
        compare(base, replace(base, ids=list(reversed(base.ids))), CFG)
    with pytest.raises(PairingError):
        compare(base, replace(base, labels=list(reversed(base.labels))), CFG)
    yt = list(base.y_true)
    yt[0] = base.labels[1] if yt[0] != base.labels[1] else base.labels[2]
    with pytest.raises(PairingError):
        compare(base, replace(base, y_true=yt), CFG)


def test_deterministic_for_same_seed(base):
    c = degrade_random(base, 0.05, 3)
    a, b = compare(base, c, CFG), compare(base, c, CFG)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_save_load_roundtrip_and_report(base, tmp_path):
    base.save(tmp_path / "p.json")
    loaded = PredictionSet.load(tmp_path / "p.json")
    assert loaded.y_pred == base.y_pred and loaded.ok == base.ok
    r = compare(base, degrade_random(base, 0.10, 0), CFG)
    r.save(tmp_path / "r.json")
    assert '"status": "FAILED"' in (tmp_path / "r.json").read_text()
    assert "Status: FAILED" in r.explain()
