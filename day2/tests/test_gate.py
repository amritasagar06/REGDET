import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from regdet import gate as G
from regdet.replay import CacheMiss, RecordingClient, Recordings, ReplayClient, request_key
from regdet.systems.llm_classifier import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[1]
REQUEST = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "temperature": 0,
           "max_tokens": 10, "response_format": {"type": "json_object"}}


class Model:
    """Fake provider: answers with the gold label; `bad` makes it answer the first label."""

    def __init__(self, gate_, bad=False):
        self.gold = {e["text"].strip(): e["label_name"] for e in gate_.examples}
        self.first, self.bad, self.calls = gate_.labels[0], bad, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, **_):
        self.calls += 1
        text = messages[-1]["content"].removeprefix("<customer_query>\n").removesuffix("\n</customer_query>")
        content = json.dumps({"label": self.first if self.bad else self.gold[text]})
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


@pytest.fixture
def config(tmp_path):
    c = json.loads((ROOT / "gate" / "config.json").read_text(encoding="utf-8"))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text((ROOT / c["prompt"]).read_text(encoding="utf-8"), encoding="utf-8")
    c.update(prompt=str(prompt), data=str(ROOT / c["data"]), labels=str(ROOT / c["labels"]),
             recordings=str(tmp_path / "rec.jsonl"), baseline=str(tmp_path / "base.json"))
    return G.GateConfig(**c)


def approved(config):
    gate = G.Gate(config)
    assert G.record(gate, Model(gate), min_interval=0) == 0
    assert G.approve(gate, config.baseline) == 0
    return gate


def change_prompt(config):
    with open(config.prompt, "a", encoding="utf-8") as f:
        f.write("\nAlways answer with the first label.")


@pytest.mark.parametrize("field,value", [("model", "x"), ("max_tokens", 11), ("temperature", 1),
                                         ("messages", []), ("response_format", None)])
def test_key_covers_the_whole_request(field, value):
    assert request_key(REQUEST) != request_key({**REQUEST, field: value})


def test_key_ignores_timeout():
    assert request_key(REQUEST) == request_key({**REQUEST, "timeout": 5})


def test_cache_miss_is_not_swallowed(tmp_path):
    with pytest.raises(CacheMiss):
        ReplayClient(Recordings(tmp_path / "r.jsonl")).create(**REQUEST)


def test_outage_is_never_recorded(tmp_path):
    def down(**_):
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://x"))

    store = Recordings(tmp_path / "r.jsonl")
    inner = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=down)))
    with pytest.raises(openai.APIConnectionError):
        RecordingClient(inner, store).create(**REQUEST)
    assert not store.entries


def test_unchanged_passes(config):
    approved(config)
    assert G.check(G.Gate(config), config.baseline) == G.EXIT_OK


def test_changed_prompt_requires_evaluation(config):
    approved(config)
    change_prompt(config)
    assert G.check(G.Gate(config), config.baseline) == G.EXIT_REQUIRED


def test_recorded_broken_prompt_fails(config):
    approved(config)
    change_prompt(config)
    gate = G.Gate(config)
    G.record(gate, Model(gate, bad=True), min_interval=0)
    assert G.check(gate, config.baseline) == G.EXIT_FAILED


def test_recording_resumes_without_new_calls(config):
    gate = approved(config)
    model = Model(gate)
    G.record(G.Gate(config), model, min_interval=0)
    assert model.calls == 0


def test_seed_reuses_a_saved_run(config, tmp_path):
    gate = G.Gate(config)
    version = gate.classifier(client=None).prompt_version
    rows = [{"example_id": e["id"], "text": e["text"], "status": "ok", "model": config.model,
             "prompt_version": version, "raw_response": json.dumps({"label": e["label_name"]})}
            for e in gate.examples]
    checkpoint = tmp_path / "ckpt.jsonl"
    checkpoint.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert G.seed(gate, str(checkpoint)) == 0
    assert gate.replay()[1] == []


def test_gate_model_matches_classifier_default():
    assert G.load_config(ROOT / "gate" / "config.json").model == DEFAULT_MODEL
