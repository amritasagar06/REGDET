import sys
from dataclasses import replace
from pathlib import Path

import pytest

from regdet.evaluation.regression import INVALID, PredictionSet, Status, compare
from regdet.evaluation.simulation import synthetic_predictions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from migrate_prediction_status import migrate

BASE = synthetic_predictions(n=400, k=20)


def break_share(share: float, status: str) -> PredictionSet:
    n = round(share * len(BASE.ids))
    out = replace(BASE, run_id="cand", y_pred=list(BASE.y_pred), ok=list(BASE.ok), status=list(BASE.status))
    for i in range(n):
        out.y_pred[i], out.ok[i], out.status[i] = INVALID, False, status
    return out


@pytest.mark.parametrize("share", [0.10, 0.20, 0.60])
def test_many_invalid_outputs_fail(share):
    assert compare(BASE, break_share(share, "invalid_output")).status is Status.FAILED


def test_some_invalid_outputs_warn():
    assert compare(BASE, break_share(0.05, "invalid_output")).status is Status.WARNING


@pytest.mark.parametrize("share", [0.20, 0.60, 1.0])
def test_outage_is_inconclusive(share):
    assert compare(BASE, break_share(share, "api_error")).status is Status.INCONCLUSIVE


def test_legacy_failed_loads_as_unknown_and_acts_as_outage():
    d = break_share(0.20, "invalid_output").to_dict()
    for r in d["records"]:
        if r["status"] != "ok":
            r["status"] = "failed"
    loaded = PredictionSet.from_dict(d)
    assert loaded.statuses.count("unknown") == 80
    assert compare(BASE, loaded).status is Status.INCONCLUSIVE


def test_invalid_counts_as_wrong():
    r = compare(BASE, break_share(0.20, "invalid_output"))
    assert r.candidate_accuracy < r.baseline_accuracy


def test_status_survives_save_and_load(tmp_path):
    ps = break_share(0.20, "invalid_output")
    ps.save(tmp_path / "p.json")
    assert PredictionSet.load(tmp_path / "p.json").statuses == ps.statuses


def test_migration_updates_only_when_the_summary_proves_it():
    preds = {"records": [{"status": "ok"}, {"status": "failed"}]}
    assert migrate(preds, {"status_counts": {"invalid_output": 1}}) == 1
    assert preds["records"][1]["status"] == "invalid_output"
    for counts in ({"invalid_output": 1, "api_error": 1}, {"invalid_output": 2}):
        with pytest.raises(ValueError):
            migrate({"records": [{"status": "failed"}]}, {"status_counts": counts})
