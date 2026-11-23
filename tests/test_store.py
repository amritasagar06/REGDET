from regdet.models import CaseResult, RunRecord
from regdet.store import previous_run, recent_runs, save_run


def run(rid, ts, passed, provider="p"):
    rs = [CaseResult(case_id=f"c{i}", expected_category="billing", predicted_category="billing",
                     predicted_summary="s", passed=i < passed, judge_score=4.0, latency_ms=1.0, tokens=5)
          for i in range(10)]
    return RunRecord(run_id=rid, prompt_version="v1", model="m", provider=provider,
                     dataset_version="1", timestamp=ts, results=rs)


def test_round_trip(tmp_path):
    db = str(tmp_path / "h.db")
    save_run(db, run("a", "2026-01-01T00:00:00", 7))
    back = previous_run(db, "p")
    assert back.run_id == "a" and len(back.results) == 10 and back.pass_rate == 0.7
    assert back.results[0].judge_score == 4.0


def test_previous_run_is_latest_for_that_provider(tmp_path):
    db = str(tmp_path / "h.db")
    save_run(db, run("old", "2026-01-01T00:00:00", 5))
    save_run(db, run("new", "2026-01-02T00:00:00", 9))
    save_run(db, run("other", "2026-01-03T00:00:00", 1, provider="q"))
    assert previous_run(db, "p").run_id == "new"
    assert previous_run(db, "nobody") is None


def test_recent_runs_oldest_first_and_limited(tmp_path):
    db = str(tmp_path / "h.db")
    for i in range(5):
        save_run(db, run(f"r{i}", f"2026-01-0{i + 1}T00:00:00", i))
    ids = [r[0] for r in recent_runs(db, "p", 3)]
    assert ids == ["r2", "r3", "r4"]
