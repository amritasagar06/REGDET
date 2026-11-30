"""End-to-end tests of the command line (mock provider, temporary folders)."""
import json
import shutil

import pytest

from conftest import FailingProvider
from regdet import cli
from regdet.cli import main
from regdet.models import RunRecord
from regdet.store import previous_run

DATASET = "data/golden_dataset.json"


def args(tmp_path, *extra, out="out", db="h.db"):
    return ["run", "--prompt", "prompts/v1.yaml", "--provider", "mock", "--no-slack",
            "--out", str(tmp_path / out), "--db", str(tmp_path / db), *extra]


def make_baseline(tmp_path):
    assert main(args(tmp_path, out="o1", db="h1.db")) == 0
    base = tmp_path / "baseline.json"
    assert main(["promote", str(tmp_path / "o1" / "latest.json"), "--baseline", str(base)]) == 0
    return base


def test_full_run_writes_reports_and_exits_zero(tmp_path, capsys):
    assert main(args(tmp_path)) == 0
    out = tmp_path / "out"
    assert (out / "latest.json").exists() and (out / "summary.md").exists()
    assert list(out.glob("report_*.html"))


def test_outage_is_inconclusive_not_a_false_critical(tmp_path, monkeypatch):
    base = make_baseline(tmp_path)
    monkeypatch.setattr(cli, "get_provider", lambda name: FailingProvider())
    code = main(args(tmp_path, "--baseline", str(base), out="o2", db="h2.db"))
    assert code == 3                                              # inconclusive, not 1 (critical)
    summary = (tmp_path / "o2" / "summary.md").read_text(encoding="utf-8")
    assert "INCONCLUSIVE" in summary and "401" in summary and "no regression is claimed" in summary
    assert "CRITICAL" not in summary
    assert previous_run(str(tmp_path / "h2.db"), "openai") is None   # not stored in history
    assert not (tmp_path / "o2" / "latest.json").exists()            # cannot be promoted by accident


def test_relabelled_cases_do_not_create_fake_regressions(tmp_path):
    base = make_baseline(tmp_path)
    data = json.load(open(DATASET, encoding="utf-8"))
    for c in data["cases"][:2]:                                   # relabel two cases
        c["expected_category"] = "billing" if c["expected_category"] != "billing" else "account"
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps(data), encoding="utf-8")
    code = main(args(tmp_path, "--baseline", str(base), "--dataset", str(ds), out="o3", db="h3.db"))
    assert code == 0                                              # warning, never a fake critical
    summary = (tmp_path / "o3" / "summary.md").read_text(encoding="utf-8")
    assert "expected label changed" in summary and "fingerprint" in summary
    assert "WARNING" in summary


def test_old_baseline_without_fingerprint_is_flagged(tmp_path):
    base = make_baseline(tmp_path)
    d = json.load(open(base, encoding="utf-8"))
    d.pop("dataset_hash")
    base.write_text(json.dumps(d), encoding="utf-8")
    assert main(args(tmp_path, "--baseline", str(base), out="o4", db="h4.db")) == 0
    assert "no dataset fingerprint" in (tmp_path / "o4" / "summary.md").read_text(encoding="utf-8")


def test_partial_run_is_not_saved_and_cannot_be_promoted(tmp_path, capsys):
    assert main(args(tmp_path, "--limit", "5")) == 0
    assert previous_run(str(tmp_path / "h.db"), "mock") is None   # history stays clean
    latest = str(tmp_path / "out" / "latest.json")
    target = str(tmp_path / "b.json")
    assert main(["promote", latest, "--baseline", target]) == 2   # refused
    assert "partial" in capsys.readouterr().out
    assert main(["promote", latest, "--baseline", target, "--force"]) == 0


def test_promote_refuses_a_run_with_errors(tmp_path):
    assert main(args(tmp_path)) == 0
    d = json.load(open(tmp_path / "out" / "latest.json", encoding="utf-8"))
    d["results"][0].update(predicted_category=None, passed=False, error="boom")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    assert main(["promote", str(bad), "--baseline", str(tmp_path / "b.json")]) == 2


def test_provider_mismatch_is_a_config_error(tmp_path):
    base = make_baseline(tmp_path)                                # baseline made with mock
    d = json.load(open(base, encoding="utf-8"))
    d["provider"] = "openai"
    base.write_text(json.dumps(d), encoding="utf-8")
    assert main(args(tmp_path, "--baseline", str(base), out="o5", db="h5.db")) == 2


def test_bad_prompt_is_still_detected_as_critical(tmp_path):
    base = make_baseline(tmp_path)
    bad = tmp_path / "bad.yaml"
    shutil.copy("prompts/v1.yaml", bad)
    import re
    text = bad.read_text(encoding="utf-8")
    text = re.sub(r"^mock_noise:.*$", "mock_noise: 0.3", text, flags=re.M) if "mock_noise" in text \
        else text + "\nmock_noise: 0.3\n"
    bad.write_text(text, encoding="utf-8")
    code = main(["run", "--prompt", str(bad), "--provider", "mock", "--no-slack", "--baseline", str(base),
                 "--out", str(tmp_path / "o6"), "--db", str(tmp_path / "h6.db")])
    assert code == 1                                              # real regressions still block
