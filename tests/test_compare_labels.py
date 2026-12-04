"""compare() must work for any label set (BANKING77 has 77 intents) and ignore tiny classes."""
from regdet.compare import MIN_CATEGORY_N, compare
from regdet.models import CaseResult, RunRecord


def run_of(spec: dict[str, list[bool]]) -> RunRecord:
    rs = [CaseResult(case_id=f"{label}-{i}", expected_category=label, predicted_category="x", passed=p)
          for label, passes in spec.items() for i, p in enumerate(passes)]
    return RunRecord(run_id="r", prompt_version="v", model="m", provider="mock",
                     dataset_version="d", timestamp="t", results=rs)


def test_per_intent_breakdown_comes_from_the_data():
    spec = {f"intent_{i}": [True] * 6 for i in range(77)}
    c = compare(run_of(spec), run_of(spec))
    assert len(c.per_category) == 77 and c.status == "pass"
    assert all(v["n"] == 6 for v in c.per_category.values())


def test_one_intent_collapsing_triggers_a_warning():
    base = {f"intent_{i}": [True] * 40 for i in range(77)}
    cur = dict(base, intent_3=[False] * 20 + [True] * 20)   # overall drop is only ~0.65%
    c = compare(run_of(cur), run_of(base))
    assert c.status == "warning" and "intent_3" in " ".join(c.reasons)


def test_tiny_classes_do_not_trigger_the_per_intent_warning():
    n = MIN_CATEGORY_N - 1
    base = {"big": [True] * 500, "tiny": [True] * n}
    cur = {"big": [True] * 500, "tiny": [False] * n}
    assert compare(run_of(cur), run_of(base)).status == "pass"