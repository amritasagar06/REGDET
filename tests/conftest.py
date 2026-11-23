"""Shared test helpers: a fake OpenAI-compatible HTTP server and stub providers."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from regdet.providers import MockProvider


class FakeLLM:
    """State of the fake server. Tests change these fields to script behaviour."""
    def __init__(self):
        self.script = []              # statuses consumed in order, e.g. [429, 429]; then normal replies
        self.requests = []            # (monotonic time, request body) for every request received
        self.delay = 0.0              # seconds the server sleeps before answering
        self.reject_json_mode = False  # answer 400 when the request asks for response_format


@pytest.fixture
def fake_llm(monkeypatch):
    state = FakeLLM()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((time.monotonic(), body))
            if state.delay:
                time.sleep(state.delay)
            if state.reject_json_mode and "response_format" in body:
                return self._send(400, {"error": {"message": "response_format not supported"}})
            if state.script:
                code = state.script.pop(0)
                if code != 200:
                    return self._send(code, {"error": {"message": f"scripted {code}"}})
            msgs = body["messages"]
            if msgs[0]["content"].startswith("You grade"):
                out = {"score": 4, "reason": "ok"}
            else:
                out = MockProvider._classify(msgs[-1]["content"], 0.0)
            self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": json.dumps(out)}}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})

    class QuietServer(ThreadingHTTPServer):
        def handle_error(self, request, client_address):  # clients that time out on purpose cause BrokenPipe
            pass

    server = QuietServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}/v1")
    monkeypatch.setenv("REQUESTS_PER_MINUTE", "0")
    monkeypatch.setenv("REQUEST_TIMEOUT", "5")
    monkeypatch.setattr("regdet.providers.BACKOFF_BASE", 0.01)  # retries are instant in tests
    yield state
    server.shutdown()


class FailingProvider:
    """Simulates a provider outage or a bad API key: every call fails."""
    name = "openai"

    async def chat(self, **kwargs):
        raise RuntimeError("AuthenticationError: Error code: 401 - Invalid API Key")


class JudgeFailsProvider(MockProvider):
    """Classification works, the judge call fails."""
    async def chat(self, *, task, **kwargs):
        if task == "judge":
            raise RuntimeError("judge down")
        return await super().chat(task=task, **kwargs)
