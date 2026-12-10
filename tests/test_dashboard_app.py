import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")
LABELS = ["a", "b", "c"]


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def pred_set(run_id: str, y_pred: list[str]) -> dict:
    y_true = ["a", "a", "b", "b", "c", "c"]
    return {"run_id": run_id, "dataset_fingerprint": "fp1", "labels": LABELS,
            "records": [{"id": f"e{i}", "y_true": t, "y_pred": p, "status": "ok"}
                        for i, (t, p) in enumerate(zip(y_true, y_pred, strict=True))]}


def regression() -> dict:
    return {"status": "WARNING", "reason": "macro-F1 dropped", "baseline_run": "good", "candidate_run": "bad",
            "dataset_fingerprint": "fp1", "n_examples": 6, "baseline_macro_f1": 1.0, "candidate_macro_f1": 0.5,
            "delta_macro_f1": -0.5, "ci_low": -0.7, "ci_high": -0.2, "confidence": 0.95,
            "baseline_accuracy": 1.0, "candidate_accuracy": 0.5, "mcnemar_p": 0.25,
            "baseline_failure_rate": 0.0, "candidate_failure_rate": 0.0,
            "per_class_regressions": [{"label": "a", "baseline_f1": 1.0, "candidate_f1": 0.0,
                                       "delta": -1.0, "support": 2}],
            "config": {"warn_delta": 0.01, "fail_delta": 0.03}}


def _run(folder: Path) -> AppTest:
    import os
    os.environ["REGDET_REPORTS_DIR"] = str(folder)
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.fixture(autouse=True)
def _restore_env():
    import os
    before = os.environ.get("REGDET_REPORTS_DIR")
    yield
    if before is None:
        os.environ.pop("REGDET_REPORTS_DIR", None)
    else:
        os.environ["REGDET_REPORTS_DIR"] = before


def test_empty_reports_folder_shows_instructions(tmp_path):
    at = _run(tmp_path)
    assert not at.exception
    assert any("No saved reports" in i.value for i in at.info)


def test_missing_reports_folder_shows_a_message(tmp_path):
    at = _run(tmp_path / "nope")
    assert not at.exception
    assert any("does not exist" in e.value for e in at.error)


def test_populated_folder_shows_saved_values_and_switches_runs(tmp_path):
    write(tmp_path / "predictions" / "good.json", pred_set("good", ["a", "a", "b", "b", "c", "c"]))
    write(tmp_path / "predictions" / "bad.json", pred_set("bad", ["b", "b", "b", "b", "c", "a"]))
    write(tmp_path / "regression_good_vs_bad.json", regression())
    (tmp_path / "eval_broken.json").write_text("{oops", encoding="utf-8")

    at = _run(tmp_path)
    assert not at.exception
    first = {m.label: m.value for m in at.metric[:3]}
    sel = at.selectbox(key="run_select")
    assert len(sel.options) == 2
    other = next(i for i in range(2) if i != sel.index)
    at = sel.select_index(other).run()
    assert not at.exception
    second = {m.label: m.value for m in at.metric[:3]}
    assert first["Macro-F1"] != second["Macro-F1"]          # selecting another run changes the data
    assert {first["Macro-F1"], second["Macro-F1"]} == {"1.0000", "0.4444"}


def test_regression_tab_renders_saved_result(tmp_path):
    write(tmp_path / "predictions" / "good.json", pred_set("good", ["a", "a", "b", "b", "c", "c"]))
    write(tmp_path / "predictions" / "bad.json", pred_set("bad", ["b", "b", "b", "b", "c", "a"]))
    write(tmp_path / "regression_good_vs_bad.json", regression())
    at = _run(tmp_path)
    assert not at.exception
    assert any("macro-F1 dropped" in w.value for w in at.warning)