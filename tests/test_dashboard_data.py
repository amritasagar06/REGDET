import json

import pytest

from regdet.dashboard_data import (
    ReportError,
    aa_rows,
    compare_story,
    detector_rows,
    detector_settings,
    detector_summary,
    explain_decision,
    load_eval_report,
    load_regression,
    match_run,
    metrics_from_predictions,
    normalize_ops,
    real_regression_rows,
    reports_signature,
    run_story,
    scan_reports,
    summary_path_for,
    top_confusions,
)
from regdet.evaluation.regression import (
    INVALID,
    PredictionSet,
    RegressionConfig,
    compare,
)

LABELS = ["a", "b", "c"]


def pset(y_pred, ok, run_id="r", fp="fp1"):
    y_true = ["a", "a", "b", "b", "c", "c"]
    return PredictionSet(run_id, fp, LABELS, [f"e{i}" for i in range(6)], y_true, y_pred, ok)


# a:1/2 right, one a predicted as b, one c has no valid answer
PS = pset(["a", "b", "b", "b", "c", INVALID], [True, True, True, True, True, False])


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def eval_report(run_id="e1", macro_f1=0.5):
    labels = LABELS
    return {
        "schema_version": 1, "created_at": "2026-12-07T05:26:51+00:00",
        "run": {"run_id": run_id, "prompt_version": "v1", "model": "m", "provider": "local",
                "run_timestamp": "2026-12-07T05:26:51+00:00", "partial": False},
        "dataset": {"split": "dev", "hash": "abc123", "taxonomy_fingerprint": "f" * 64, "num_labels": 3},
        "counts": {"total": 6, "answered": 6, "correct": 3, "invalid_output": 0,
                   "provider_error": 1, "unknown_failure": 0},
        "aggregate": {"accuracy": 0.5, "macro_f1": macro_f1, "weighted_f1": 0.5},
        "per_class": [{"label": x, "id": i, "precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
                      for i, x in enumerate(labels)],
        "confusion_matrix": {"labels": labels, "matrix": [[1, 1, 0], [0, 2, 0], [0, 0, 1]],
                             "unanswered_per_class": [0, 0, 1]},
    }


def regression(**over):
    d = {"status": "WARNING", "reason": "r", "baseline_run": "b", "candidate_run": "c",
         "dataset_fingerprint": "fp1", "n_examples": 6, "baseline_macro_f1": 0.8, "candidate_macro_f1": 0.7,
         "delta_macro_f1": -0.1, "ci_low": -0.2, "ci_high": 0.0, "baseline_accuracy": 0.8,
         "candidate_accuracy": 0.7, "mcnemar_p": 0.5, "baseline_failure_rate": 0.0,
         "candidate_failure_rate": 0.0}
    return {**d, **over}


# ------------------------------- scoring ------------------------------- #
def test_metrics_match_hand_computation():
    m = metrics_from_predictions(PS)
    f1_a, f1_b, f1_c = 2 / 3, 0.8, 2 / 3
    assert m["aggregate"]["macro_f1"] == pytest.approx((f1_a + f1_b + f1_c) / 3)
    assert m["aggregate"]["weighted_f1"] == pytest.approx((f1_a + f1_b + f1_c) / 3)   # equal support
    assert m["aggregate"]["accuracy"] == pytest.approx(4 / 6)
    assert m["aggregate"]["accuracy_answered"] == pytest.approx(4 / 5)
    assert m["counts"] == {"total": 6, "answered": 5, "correct": 4, "failed": 1}
    assert m["matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert m["unanswered_per_class"] == [0, 0, 1]
    by = {c["label"]: c for c in m["per_class"]}
    assert by["b"]["precision"] == pytest.approx(2 / 3) and by["b"]["recall"] == 1.0
    assert (by["c"]["tp"], by["c"]["fp"], by["c"]["fn"], by["c"]["unanswered"]) == (1, 0, 1, 1)


def test_macro_f1_agrees_with_regression_detector():
    detector = compare(PS, PS, RegressionConfig(n_bootstrap=10))
    assert metrics_from_predictions(PS)["aggregate"]["macro_f1"] == pytest.approx(detector.baseline_macro_f1)
    assert metrics_from_predictions(PS)["aggregate"]["accuracy"] == pytest.approx(detector.baseline_accuracy)


def test_unknown_true_label_is_rejected():
    bad = PredictionSet("r", "fp", LABELS, ["e0"], ["zzz"], ["a"], [True])
    with pytest.raises(ReportError):
        metrics_from_predictions(bad)


def test_empty_prediction_file_is_rejected():
    with pytest.raises(ReportError):
        metrics_from_predictions(PredictionSet("r", "fp", LABELS, [], [], [], []))


# ------------------------------- operations ------------------------------- #
def test_normalize_ops_new_and_legacy_and_none():
    new = normalize_ops({"operations": {"latency_ms": {"p50": 1}}})
    assert new["legacy"] is False and new["latency_ms"]["p50"] == 1
    old = normalize_ops({"n_examples": 10, "status_counts": {"ok": 9, "invalid_output": 1},
                         "latency_ms_p50": 5.0, "latency_ms_p95": 9.0, "prompt_tokens_total": 100,
                         "completion_tokens_total": 20, "n_with_token_usage": 9, "total_retries": 2})
    assert old["legacy"] is True and old["cost"] is None
    assert old["latency_ms"]["p95"] == 9.0 and old["requests"]["retries"] == 2
    assert normalize_ops({"unrelated": 1}) is None


def test_summary_path_pairing(tmp_path):
    assert summary_path_for(tmp_path / "llm_dev.json").name == "llm_dev_run_summary.json"
    assert summary_path_for(tmp_path / "llm_dev_run2.json").name == "llm_dev_run_summary_run2.json"
    assert summary_path_for(tmp_path / "tfidf_dev.json") is None


# ------------------------------- loaders ------------------------------- #
def test_eval_report_shown_as_saved(tmp_path):
    write(tmp_path / "eval_e1.json", eval_report(macro_f1=0.1234))
    run = load_eval_report(tmp_path / "eval_e1.json", tmp_path)
    assert run.aggregate["macro_f1"] == 0.1234 and run.counts["failed"] == 1
    assert run.dataset_hash == "abc123" and run.timestamp_basis == "run"


def test_eval_report_missing_section_is_a_clear_error(tmp_path):
    d = eval_report()
    del d["confusion_matrix"]
    write(tmp_path / "eval_x.json", d)
    with pytest.raises(ReportError, match="confusion_matrix"):
        load_eval_report(tmp_path / "eval_x.json", tmp_path)


def test_eval_report_non_square_matrix_rejected(tmp_path):
    d = eval_report()
    d["confusion_matrix"]["matrix"] = [[1, 0], [0, 1]]
    write(tmp_path / "eval_x.json", d)
    with pytest.raises(ReportError):
        load_eval_report(tmp_path / "eval_x.json", tmp_path)


def test_regression_validation(tmp_path):
    write(tmp_path / "regression_ok.json", regression())
    assert load_regression(tmp_path / "regression_ok.json")["per_class_regressions"] == []
    write(tmp_path / "regression_bad.json", regression(status="MAYBE"))
    with pytest.raises(ReportError):
        load_regression(tmp_path / "regression_bad.json")
    write(tmp_path / "regression_short.json", {"status": "PASS"})
    with pytest.raises(ReportError, match="missing"):
        load_regression(tmp_path / "regression_short.json")


# ------------------------------- scanning ------------------------------- #
def build_reports(root):
    write(root / "eval_e1.json", eval_report("e1"))
    write(root / "regression_b_vs_c.json", regression())
    write(root / "predictions" / "tfidf_dev.json", PS.to_dict())
    write(root / "predictions" / "llm_dev.json", pset(["a"] * 6, [True] * 6, run_id="c").to_dict())
    write(root / "predictions" / "llm_dev_run_summary.json", {
        "model": "mdl", "prompt_version": "pv", "complete": False, "n_examples": 6, "n_subset": 10,
        "operations": {"latency_ms": {"p50": 12.0}}})
    write(root / "predictions" / "dev_subset_ids.json", {"ids": ["e0"]})
    write(root / "predictions" / "other.json", {"hello": "world"})
    write(root / "detector_validation.json", {"scenarios": {}})


def test_scan_finds_runs_regressions_and_links_operations(tmp_path):
    build_reports(tmp_path)
    scan = scan_reports(tmp_path)
    assert scan.problems == []
    assert sorted(r.kind for r in scan.runs) == ["eval report", "predictions", "predictions"]
    llm = next(r for r in scan.runs if r.run_id == "c")
    assert llm.model == "mdl" and llm.operations["latency_ms"]["p50"] == 12.0
    assert any("Partial export" in n for n in llm.notes)
    assert len(scan.regressions) == 1 and "detector" in scan.validation


def test_match_run_requires_same_run_and_same_examples(tmp_path):
    build_reports(tmp_path)
    runs = scan_reports(tmp_path).runs
    assert match_run(runs, "c", "fp1") is not None
    assert match_run(runs, "c", "other-fingerprint") is None
    assert match_run(runs, "nope", "fp1") is None


def test_broken_files_are_reported_not_raised(tmp_path):
    build_reports(tmp_path)
    (tmp_path / "eval_bad.json").write_text("{oops", encoding="utf-8")
    write(tmp_path / "predictions" / "broken_set.json", {"records": [{"id": "x"}], "labels": ["a"],
                                                          "run_id": "r", "dataset_fingerprint": "f"})
    (tmp_path / "regression_bad.json").write_text("[]", encoding="utf-8")
    scan = scan_reports(tmp_path)
    assert len(scan.problems) == 3
    assert any("eval_bad.json" in p and "not valid JSON" in p for p in scan.problems)
    assert len(scan.runs) == 3          # the good files still load


def test_empty_and_missing_folders(tmp_path):
    scan = scan_reports(tmp_path)
    assert scan.runs == [] and scan.regressions == [] and scan.problems == []
    assert scan_reports(tmp_path / "does-not-exist").runs == []
    assert reports_signature(tmp_path / "does-not-exist") == ()


def test_signature_changes_when_a_file_changes(tmp_path):
    write(tmp_path / "eval_e1.json", eval_report())
    before = reports_signature(tmp_path)
    write(tmp_path / "eval_e2.json", eval_report("e2"))
    assert reports_signature(tmp_path) != before


# ------------------------------- views ------------------------------- #
def test_top_confusions_order_and_share(tmp_path):
    write(tmp_path / "eval_e1.json", eval_report())
    run = load_eval_report(tmp_path / "eval_e1.json", tmp_path)
    rows = top_confusions(run)
    assert rows == [{"true_intent": "a", "predicted_intent": "b", "count": 1, "share_of_true_intent": 0.5}]


def test_validation_row_builders_tolerate_missing_fields():
    rows = detector_rows({"scenarios": {"s": {"n_runs": 3, "status_counts": {"PASS": 3},
                                              "mean_delta_macro_f1": 0.0}}})
    assert rows[0]["PASS"] == 3 and rows[0]["FAILED"] is None
    assert real_regression_rows({"results": [{"scenario": "x", "status": "PASS"}]})[0]["Scenario"] == "x"
    assert real_regression_rows({}) == []
    assert [r["Comparison"] for r in aa_rows({"result": {"status": "PASS"}})] == [
        "All examples (failures count as wrong)"]
    assert aa_rows({}) == []


# ------------------------------- plain-English explanations ------------------------------- #
def _reg_inputs():
    return [  # (delta, lo, hi, n, invalid_b, invalid_c, error_b, error_c)
        (0.0, -0.01, 0.01, 385, 0.0, 0.0, 0.0, 0.0),          # PASS
        (-0.02, -0.04, 0.01, 385, 0.0, 0.0, 0.0, 0.0),        # WARNING, CI spans 0
        (-0.0257, -0.076, 0.0205, 385, 0.0, 0.044, 0.0, 0.0),  # WARNING (the real LLM-vs-TF-IDF case)
        (-0.05, -0.08, -0.02, 385, 0.0, 0.0, 0.0, 0.0),       # FAILED
        (-0.05, -0.08, 0.01, 385, 0.0, 0.0, 0.0, 0.0),        # WARNING: big drop but CI spans 0
        (-0.05, -0.08, -0.02, 100, 0.0, 0.0, 0.0, 0.0),       # INCONCLUSIVE: too few examples
        (-0.05, -0.08, -0.02, 385, 0.0, 0.0, 0.0, 0.06),      # INCONCLUSIVE: provider errors
        (-0.39, -0.45, -0.33, 385, 0.0, 0.6, 0.0, 0.0),       # FAILED: invalid output
        (0.0, -0.01, 0.01, 385, 0.0, 0.05, 0.0, 0.0),         # WARNING: invalid output only
        (-0.01, -0.02, 0.0, 385, 0.0, 0.0, 0.0, 0.0),         # WARNING on the exact threshold
    ]


def test_explain_decision_always_agrees_with_the_detector():
    from types import SimpleNamespace

    from regdet.evaluation.regression import _decide
    cfg = RegressionConfig()
    for delta, lo, hi, n, ib, ic, eb, ec in _reg_inputs():
        base = SimpleNamespace(invalid_rate=ib, error_rate=eb, answered=round(n * (1 - eb)))
        cand = SimpleNamespace(invalid_rate=ic, error_rate=ec, answered=round(n * (1 - ec)))
        status, _ = _decide(delta, lo, hi, n, base, cand, cfg)
        reg = regression(status=status.value, n_examples=n, delta_macro_f1=delta, ci_low=lo, ci_high=hi,
                         baseline_invalid_rate=ib, candidate_invalid_rate=ic, baseline_error_rate=eb,
                         candidate_error_rate=ec, config=cfg.__dict__.copy())
        walk = explain_decision(reg)
        assert walk["derived_status"] == status.value, (delta, lo, hi, n, ib, ic, eb, ec)
        assert walk["matches_saved"] is True


def test_explain_decision_marks_unreached_steps_and_uses_saved_thresholds():
    reg = regression(status="INCONCLUSIVE", n_examples=100, config={"min_examples": 500})
    walk = explain_decision(reg)
    assert walk["steps"][0]["Answer"] == "No" and "500" in walk["steps"][0]["Detail"]
    assert all(s["Answer"] == "not reached" for s in walk["steps"][1:])
    assert walk["derived_status"] == "INCONCLUSIVE"


def test_explain_decision_flags_a_disagreeing_saved_status():
    reg = regression(status="PASS", n_examples=385, ci_high=-0.01)   # delta -0.1, CI below 0: FAILED
    walk = explain_decision(reg)
    assert walk["derived_status"] == "FAILED" and walk["matches_saved"] is False


def test_compare_story_reports_numbers_and_unusable_answers():
    reg = regression(candidate_failure_rate=0.05, candidate_accuracy=0.76, baseline_accuracy=0.8,
                     ci_low=-0.2, ci_high=0.05)
    text = " ".join(compare_story(reg))
    assert "0.7000" in text and "0.8000" in text and "-0.1000" in text
    assert "includes 0" in text and "5.0%" in text and "WARNING" in text
    assert "80.0%" in text                       # 0.76 / 0.95 answered-only accuracy
    assert "suggests most of the drop" in text   # answered-only accuracy is about equal
    clean = " ".join(compare_story(regression(baseline_failure_rate=0.0, candidate_failure_rate=0.0)))
    assert "no valid label" not in clean


def test_run_story_names_weak_intents_and_failures(tmp_path):
    from regdet.dashboard_data import RunView
    m = metrics_from_predictions(PS)
    run = RunView(key="k", kind="predictions", run_id="r", model=None, prompt_version=None, provider=None,
                  split=None, timestamp=None, timestamp_basis="file saved", dataset_hash=None,
                  taxonomy_fingerprint=None, set_fingerprint="fp1", n_labels=3, counts=m["counts"],
                  aggregate=m["aggregate"], per_class=m["per_class"], labels=m["labels"],
                  matrix=m["matrix"], unanswered_per_class=m["unanswered_per_class"])
    text = " ".join(run_story(run))
    assert "4 of 6" in text and "1 (16.7%)" in text and "Macro-F1 0.7111" in text
    assert "Weakest intents" in text


def test_detector_settings_prefers_saved_config_then_defaults():
    cfg, saved = detector_settings([regression(config={"warn_delta": 0.02})])
    assert saved is True and cfg["warn_delta"] == 0.02 and cfg["fail_delta"] == RegressionConfig().fail_delta
    cfg, saved = detector_settings([])
    assert saved is False and cfg["warn_delta"] == RegressionConfig().warn_delta


def test_detector_summary_counts_false_alarms_and_detections():
    d = {"scenarios": {
        "A/A identical": {"n_runs": 20, "status_counts": {"PASS": 20, "WARNING": 0, "FAILED": 0}},
        "A/A noise": {"n_runs": 20, "status_counts": {"PASS": 19, "WARNING": 1, "FAILED": 0}},
        "degrade 1%": {"n_runs": 20, "status_counts": {"PASS": 3, "WARNING": 17, "FAILED": 0}},
        "degrade 5%": {"n_runs": 20, "status_counts": {"PASS": 0, "WARNING": 0, "FAILED": 20}}}}
    assert detector_summary(d) == {"unchanged_runs": 40, "false_alarms": 1, "changed_runs": 40,
                                   "flagged": 37, "failed": 20}
    rows = detector_rows(d)
    assert rows[2]["Flagged (%)"] == 85 and rows[0]["Flagged (%)"] == 0


def test_run_story_flags_partial_sets_and_skips_perfect_intents():
    from regdet.dashboard_data import RunView
    ps = PredictionSet("r", "fp", LABELS, ["e0", "e1"], ["a", "a"], ["a", "a"], [True, True])
    m = metrics_from_predictions(ps)
    run = RunView(key="k", kind="predictions", run_id="r", model=None, prompt_version=None, provider=None,
                  split=None, timestamp=None, timestamp_basis="file saved", dataset_hash=None,
                  taxonomy_fingerprint=None, set_fingerprint="fp", n_labels=3, counts=m["counts"],
                  aggregate=m["aggregate"], per_class=m["per_class"], labels=m["labels"],
                  matrix=m["matrix"], unanswered_per_class=m["unanswered_per_class"])
    text = " ".join(run_story(run))
    assert "Only **1 of 3 intents**" in text and "partial run" in text
    assert "Weakest intents" not in text            # the only intent with examples is perfect