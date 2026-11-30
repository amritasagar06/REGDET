"""Tests for the 'like for like' comparison rules (critical issues 1 and 2)."""
from regdet.compare import compare
from regdet.models import CaseResult, RunRecord

CATS = ["billing", "technical", "account", "general"]


def make_run(n=50, passed=None, errors=(), labels=None, model="m", rid="r"):
    """passed: set of case indexes that pass. errors: indexes with no usable answer."""
    passed = set(range(n)) if passed is None else passed
    rs = []
    for i in range(n):
        label = (labels or {}).get(i, CATS[i % 4])
        if i in errors:
            rs.append(CaseResult(case_id=f"c{i}", expected_category=label, error="401 Invalid API Key"))
        else:
            rs.append(CaseResult(case_id=f"c{i}", expected_category=label, predicted_category="x",
                                 passed=i in passed))
    return RunRecord(run_id=rid, prompt_version="v", model=model, provider="p",
                     dataset_version="1", timestamp="t", results=rs)


def test_errored_cases_are_not_regressions():
    base = make_run()
    cur = make_run(errors={0, 1, 2})            # 3 cases got no answer (e.g. rate limit)
    c = compare(cur, base)
    assert len(c.regressions) == 0 and c.status == "pass"
    assert len(c.excluded_errors) == 3 and c.n_compared == 47


def test_pass_rate_ignores_errored_cases():
    run = make_run(errors={0, 1})               # 48 answered, all correct
    assert run.errored == 2 and run.pass_rate == 1.0


def test_relabelled_cases_are_excluded_and_flagged():
    base = make_run()
    cur = make_run(labels={3: "billing", 4: "general"}, passed=set(range(50)) - {3, 4})
    c = compare(cur, base)
    assert sorted(c.label_changed) == ["c3", "c4"]
    assert len(c.regressions) == 0              # no fake regressions from a changed answer key
    assert c.n_compared == 48
    assert c.status == "warning"                # forces a human to re-create the baseline
    assert any("expected label changed" in r for r in c.reasons)


def test_real_regressions_are_still_detected():
    base = make_run()
    cur = make_run(passed=set(range(50)) - set(range(10)))
    c = compare(cur, base)
    assert c.status == "critical" and len(c.regressions) == 10


def test_nothing_comparable_is_never_a_pass():
    c = compare(make_run(errors=set(range(50))), make_run())
    assert c.n_compared == 0 and c.status == "warning"


def test_cases_in_only_one_run_are_reported():
    c = compare(make_run(n=40), make_run(n=50))
    assert len(c.only_in_one) == 10 and any("only one of the two runs" in r for r in c.reasons)


def test_model_difference_is_noted():
    c = compare(make_run(model="small"), make_run(model="big"))
    assert any("Model differs" in r for r in c.reasons)
