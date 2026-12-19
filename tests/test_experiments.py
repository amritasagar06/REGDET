"""Prompt variants, experiment flags on the gate, and the power-study helpers."""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from regdet import gate as G
from regdet.evaluation.simulation import synthetic_predictions
from tests.test_gate import Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import power_study  # noqa: E402
import summarize_experiments as SE  # noqa: E402

VARIANTS = sorted((ROOT / "prompts" / "experiments").glob("*.txt"))
BASE = (ROOT / "prompts" / "banking77_classifier.txt").read_text(encoding="utf-8")
RULES = BASE[BASE.index("Rules:"):]


def rows(name):
    with open(ROOT / "data" / "banking77" / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_there_are_three_variants():
    assert [p.stem for p in VARIANTS] == ["descriptions", "fewshot", "short"]


@pytest.mark.parametrize("path", VARIANTS, ids=lambda p: p.stem)
def test_variants_keep_the_safety_rules_and_label_slot(path):
    text = path.read_text(encoding="utf-8")
    assert text.count("{labels}") == 1
    assert RULES in text                       # untrusted-input rule and strict JSON format unchanged


def test_description_hints_name_real_labels():
    text = (ROOT / "prompts" / "experiments" / "descriptions.txt").read_text(encoding="utf-8")
    labels = {r["name"] for r in json.loads((ROOT / "data" / "banking77" / "labels.json").read_text())}
    hinted = [line[2:].split(":")[0] for line in text.splitlines() if line.startswith("- ") and ": " in line[:60]]
    hinted = [h for h in hinted if "_" in h]
    assert len(hinted) >= 10 and set(hinted) <= labels


def test_few_shot_examples_come_from_train_only():
    text = (ROOT / "prompts" / "experiments" / "fewshot.txt").read_text(encoding="utf-8")
    pairs = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Query: "):
            pairs.append((line[7:], json.loads(lines[i + 1][len("Answer: "):])["label"]))
    train = {(r["text"], r["label_name"]) for r in rows("train.jsonl")}
    held_out = {r["text"] for r in rows("dev.jsonl") + rows("test.jsonl")}
    assert len(pairs) >= 10
    assert all(p in train for p in pairs)
    assert not any(t in held_out for t, _ in pairs)


@pytest.fixture
def setup(tmp_path):
    c = json.loads((ROOT / "gate" / "config.json").read_text(encoding="utf-8"))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(BASE, encoding="utf-8")
    c.update(prompt=str(prompt), data=str(ROOT / c["data"]), labels=str(ROOT / c["labels"]),
             recordings=str(tmp_path / "rec.jsonl"), baseline=str(tmp_path / "base.json"))
    config = G.GateConfig(**c)
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(asdict(config)), encoding="utf-8")
    gate = G.Gate(config)
    G.record(gate, Model(gate), min_interval=0)
    G.approve(gate, config.baseline)
    return config, cfg_path, tmp_path


def test_experiment_leaves_the_baseline_alone_and_saves_outputs(setup):
    config, cfg_path, tmp = setup
    before = Path(config.baseline).read_bytes()
    variant = tmp / "variant.txt"
    variant.write_text(BASE + "\nBe careful.", encoding="utf-8")
    rec, out = tmp / "exp.jsonl", tmp / "out"
    gate = G.Gate(replace(config, prompt=str(variant), recordings=str(rec)))
    G.record(gate, Model(gate, bad=True), min_interval=0)
    args = ["--config", str(cfg_path), "--prompt", str(variant), "--recordings", str(rec)]
    assert G.main(["check", *args, "--out", str(out)]) == G.EXIT_FAILED
    assert Path(config.baseline).read_bytes() == before
    summary = json.loads(next(out.glob("experiment_*.json")).read_text(encoding="utf-8"))
    assert summary["status"] == "FAILED" and summary["prompt"] == str(variant)
    assert len(summary["per_intent_f1"]["baseline"]) == 77
    assert list((out / "predictions").glob("*.json")) and list(out.glob("regression_*.json"))
    table = SE.summary_table([summary])
    assert "FAILED" in table and "variant.txt" in table and "Per-intent" in SE.intent_table(summary)


def test_experiment_without_recordings_requires_evaluation(setup):
    config, cfg_path, tmp = setup
    variant = tmp / "variant.txt"
    variant.write_text(BASE + "\nBe careful.", encoding="utf-8")
    code = G.main(["check", "--config", str(cfg_path), "--prompt", str(variant),
                   "--recordings", str(tmp / "empty.jsonl")])
    assert code == G.EXIT_REQUIRED


def test_experiment_flags_cannot_approve_a_baseline(setup):
    _, cfg_path, tmp = setup
    with pytest.raises(SystemExit):
        G.main(["approve", "--config", str(cfg_path), "--prompt", str(tmp / "x.txt")])


def test_summarize_needs_runs(tmp_path):
    assert SE.main([str(tmp_path)]) == 2


def test_wilson_interval():
    lo, hi = power_study.wilson(50, 100)
    assert lo == pytest.approx(0.404, abs=0.002) and hi == pytest.approx(0.596, abs=0.002)
    assert power_study.wilson(0, 200)[0] == 0.0 and power_study.wilson(0, 0) == (0.0, 1.0)


def test_subsample_refuses_more_examples_than_exist():
    ps = synthetic_predictions(n=300, k=10)
    assert len(power_study.subsample(ps, 200, 0).ids) == 200
    with pytest.raises(ValueError):
        power_study.subsample(ps, 385, 0)


def test_power_study_runs_end_to_end(tmp_path, monkeypatch):
    synthetic_predictions(n=2100, k=20).save(tmp_path / "base.json")
    out, png = tmp_path / "ps.json", tmp_path / "ps.png"
    assert power_study.main(["--base", str(tmp_path / "base.json"), "--trials", "2", "--n-bootstrap", "50",
                             "--out", str(out), "--png", str(png)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["base_examples"] == 2100 and set(data["results"]) == {"200", "385", "1000", "2001"}
    assert data["results"]["200"]["0.10"]["trials"] == 2 and png.stat().st_size > 1000
    small = tmp_path / "small.json"
    synthetic_predictions(n=300, k=10).save(small)
    assert power_study.main(["--base", str(small), "--out", str(out)]) == 2
