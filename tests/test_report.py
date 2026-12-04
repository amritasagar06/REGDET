from regdet.compare import compare
from regdet.models import CaseResult, RunRecord
from regdet.report import render_html, slack_text, summary_md

NODRIFT = {"warning": False, "avg": None, "window": 7, "floor": 0.85, "enough_data": False}


def run(n, rid="r"):
    rs = [CaseResult(case_id=f"c{i}", expected_category="billing", predicted_category="billing",
                     predicted_summary="s", passed=True) for i in range(n)]
    return RunRecord(run_id=rid, prompt_version="v", model="m", provider="p",
                     dataset_version="1", timestamp="t", results=rs)


def test_summary_says_how_many_cases_were_compared():
    cur, base = run(50), run(2)                      # a stale 2-case baseline
    cmp = compare(cur, base)
    md = summary_md(cur, cmp, NODRIFT)
    assert "Pass rate (2 compared cases)" in md
    assert "only 2 could be compared" in md           # the whole-run rate is shown separately


def test_full_comparison_has_no_subset_wording():
    cur, base = run(10), run(10)
    md = summary_md(cur, compare(cur, base), NODRIFT)
    assert "Pass rate (10 compared cases)" in md and "only" not in md


def test_html_and_slack_mention_the_subset():
    cur, base = run(50), run(2)
    cmp = compare(cur, base)
    html = render_html(cur, cmp, [], NODRIFT, {})
    assert "compared cases" in html and "Whole run" in html
    assert "(on 2 compared cases)" in slack_text(cur, cmp, NODRIFT, "")

def test_slack_reports_whole_run_rate_for_subset_comparison():
    cur, base = run(50), run(2)
    cmp = compare(cur, base)

    message = slack_text(cur, cmp, NODRIFT, "")

    assert "accuracy 100% -> 100% (on 2 compared cases)" in message
    assert "Whole run: 100.0% over 50 answered cases" in message
    assert "only 2 could be compared with the baseline" in message
