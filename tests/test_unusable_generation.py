import httpx
import openai

from regdet.systems.llm_classifier import LLMClassifier, PredictionStatus


def _bad_request(msg):
    resp = httpx.Response(400, request=httpx.Request("POST", "http://x"))
    return openai.BadRequestError(msg, response=resp, body={"error": {"failed_generation": "{oops"}})


class _Client:
    def __init__(self, exc):
        self.calls = 0
        outer = self

        class C:
            def create(self, **kw):
                outer.calls += 1
                raise exc

        class Chat:
            completions = C()

        self.chat = Chat()


def _clf(exc):
    client = _Client(exc)
    return LLMClassifier(["a", "b"], client, prompt_template="{labels}", sleep=lambda s: None), client


def test_json_generation_failure_is_invalid_output_not_api_error():
    clf, client = _clf(_bad_request("Error code: 400 - Failed to validate JSON. Please adjust your prompt."))
    p = clf.classify("hello")
    assert p.status == PredictionStatus.INVALID_OUTPUT and p.label is None
    assert client.calls == 1                      # permanent: not retried
    assert "failed_generation" in (p.raw_response or "")


def test_other_bad_requests_remain_api_errors():
    clf, _ = _clf(_bad_request("Error code: 400 - model does not exist"))
    assert clf.classify("hello").status == PredictionStatus.API_ERROR