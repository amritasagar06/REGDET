"""End-to-end tests of the command line (mock provider, temporary folders, small BANKING77 subset)."""
import json
import re
import shutil

import pytest
from conftest import FailingProvider

from regdet import cli
from regdet.cli import main
from regdet.store import previous_run

DEV = "data/banking77/dev.jsonl"
LABELS = "data/banking77/labels.json"


def _write_subset(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(LABELS, folder / "labels.json")
    path = folder / "dev.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows),
                    encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    """Every 7th dev row (about 290 examples): fast, but still covers most of the 77 labels."""
    rows = [json.loads(line) for line in open(DEV, encoding="utf-8") if line.strip()]
    return str(_write_subset(tmp_path_factory.mktemp("b77small"), rows[::7]))


def args(tmp_path, ds, *extra, out="out", db="h.db"):
    return ["run", "--prompt", "prompts/v1.yaml", "--provider", "mock", "--no-slack",
            "--dataset", ds, "--out", str(tmp_path / out), "--db", str(tmp_path / db), *extra]


def make_baseline(tmp_path, ds):
    assert main(args(tmp_path, ds, out="o1", db="h1.db")) == 0
    base = tmp_path / "baseline.json"
    assert main(["promote", str(tmp_path / "o1" / "latest.json"), "--baseline", str(base)]) == 0
    return base


def test_full_run_writes_reports_and_exits_zero(tmp_path, ds):
    assert main(args(tmp_path, ds)) == 0
    out = tmp_path / "out"
    assert (out / "latest.json").exists() and (out / "summary.md").exists()
    assert list(out.glob("report_*.html"))


def test_outage_is_inconclusive_not_a_false_critical(tmp_path, ds, monkeypatch):
    base = make_baseline(tmp_path, ds)
    monkeypatch.setattr(cli, "get_provider", lambda name: FailingProvider())
    code = main(args(tmp_path, ds, "--baseline", str(base), out="o2", db="h2.db"))
    assert code == 3                                              # inconclusive, not 1 (critical)
    summary = (tmp_path / "o2" / "summary.md").read_text(encoding="utf-8")
    assert "INCONCLUSIVE" in summary and "401" in summary and "no regression is claimed" in summary
    assert "CRITICAL" not in summary
    assert previous_run(str(tmp_path / "h2.db"), "openai") is None   # not stored in history
    assert not (tmp_path / "o2" / "latest.json").exists()            # cannot be promoted by accident


def test_relabelled_cases_do_not_create_fake_regressions(tmp_path, ds):
    base = make_baseline(tmp_path, ds)
    labels = [l["name"] for l in sorted(json.load(open(LABELS, encoding="utf-8")), key=lambda l: l["id"])]
    rows = [json.loads(line) for line in open(ds, encoding="utf-8") if line.strip()]
    for r in rows[:2]:                                            # relabel two examples
        r["label"] = (r["label"] + 1) % 77
        r["label_name"] = labels[r["label"]]
    changed = _write_subset(tmp_path / "relabelled", rows)
    code = main(args(tmp_path, str(changed), "--baseline", str(base), out="o3", db="h3.db"))
    assert code == 0                                              # warning, never a fake critical
    summary = (tmp_path / "o3" / "summary.md").read_text(encoding="utf-8")
    assert "expected label changed" in summary and "fingerprint" in summary
    assert "WARNING" in summary


def test_old_baseline_without_fingerprint_is_flagged(tmp_path, ds):
    base = make_baseline(tmp_path, ds)
    d = json.load(open(base, encoding="utf-8"))
    d.pop("dataset_hash")
    base.write_text(json.dumps(d), encoding="utf-8")
    assert main(args(tmp_path, ds, "--baseline", str(base), out="o4", db="h4.db")) == 0
    assert "no dataset fingerprint" in (tmp_path / "o4" / "summary.md").read_text(encoding="utf-8")


def test_partial_run_is_not_saved_and_cannot_be_promoted(tmp_path, ds, capsys):
    assert main(args(tmp_path, ds, "--limit", "5")) == 0
    assert previous_run(str(tmp_path / "h.db"), "mock") is None   # history stays clean
    latest = str(tmp_path / "out" / "latest.json")
    target = str(tmp_path / "b.json")
    assert main(["promote", latest, "--baseline", target]) == 2   # refused
    assert "partial" in capsys.readouterr().out
    assert main(["promote", latest, "--baseline", target, "--force"]) == 0


def test_promote_refuses_a_run_with_errors(tmp_path, ds):
    assert main(args(tmp_path, ds)) == 0
    d = json.load(open(tmp_path / "out" / "latest.json", encoding="utf-8"))
    d["results"][0].update(predicted_category=None, passed=False, error="boom")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    assert main(["promote", str(bad), "--baseline", str(tmp_path / "b.json")]) == 2


def test_provider_mismatch_is_a_config_error(tmp_path, ds):
    base = make_baseline(tmp_path, ds)                            # baseline made with mock
    d = json.load(open(base, encoding="utf-8"))
    d["provider"] = "openai"
    base.write_text(json.dumps(d), encoding="utf-8")
    assert main(args(tmp_path, ds, "--baseline", str(base), out="o5", db="h5.db")) == 2


def test_bad_prompt_is_still_detected_as_critical(tmp_path, ds):
    base = make_baseline(tmp_path, ds)
    bad = tmp_path / "bad.yaml"
    shutil.copy("prompts/v1.yaml", bad)
    text = bad.read_text(encoding="utf-8")
    text = re.sub(r"^mock_noise:.*$", "mock_noise: 0.3", text, flags=re.MULTILINE) if "mock_noise" in text \
        else text + "\nmock_noise: 0.3\n"
    bad.write_text(text, encoding="utf-8")
    code = main(["run", "--prompt", str(bad), "--provider", "mock", "--no-slack", "--baseline", str(base),
                 "--dataset", ds, "--out", str(tmp_path / "o6"), "--db", str(tmp_path / "h6.db")])
    assert code == 1                                              # real regressions still block