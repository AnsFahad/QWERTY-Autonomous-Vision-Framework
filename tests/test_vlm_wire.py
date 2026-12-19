"""VLMClient with the real SDK talking HTTP to a stand-in server on this machine. No API, no cost."""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from qwerty.config import VLMConfig
from qwerty.schemas import ModelVerdict
from qwerty.vlm_client import VLMClient, price_for

pytest.importorskip("anthropic")

VERDICT = {"is_anomaly": True, "anomaly_type": "crash", "severity": "high", "confidence": 0.9,
           "reasoning": "r", "evidence_tile": 2, "first_tile": 1, "last_tile": 3}
DUMMY_KEY = "not-a-real-key"


class StandIn(ThreadingHTTPServer):
    """Records each request and answers with `status` and `body`."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.requests: list[tuple[str, dict, dict]] = []
        self.status = 200
        self.body: dict = message(json.dumps(VERDICT))


class _Handler(BaseHTTPRequestHandler):
    server: StandIn

    def do_POST(self) -> None:
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {k.lower(): v for k, v in self.headers.items()}
        self.server.requests.append((self.path, headers, payload))
        data = json.dumps(self.server.body).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


def message(text: str | None, stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [] if text is None else [{"type": "text", "text": text}],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    }


@pytest.fixture
def server(monkeypatch):
    srv = StandIn()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                 "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("ANTHROPIC_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def ask(vlm: VLMClient):
    img = np.full((90, 160, 3), 40, np.uint8)
    return vlm.ask("system text", "user text", [img], ModelVerdict, "low", 10.0, lane="verify")


def client(**kw) -> VLMClient:
    return VLMClient(VLMConfig(model="claude-opus-5-5", max_retries=0, **kw))


def test_request_on_the_wire(server):
    r = ask(client())
    assert r.error is None, r.error
    [(path, headers, body)] = server.requests
    assert path.split("?")[0] == "/v1/messages"
    assert DUMMY_KEY in headers.get("x-api-key", "") + headers.get("authorization", "")
    assert headers["anthropic-version"]
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    assert set(body) == {"model", "max_tokens", "system", "messages", "output_config", "fallbacks"}
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 3000
    assert body["system"] == "system text"
    assert body["fallbacks"] == "default"
    [turn] = body["messages"]
    assert turn["role"] == "user"
    image, text = turn["content"]
    assert image["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(image["source"]["data"]).startswith(b"\xff\xd8")
    assert text == {"type": "text", "text": "user text"}
    assert body["output_config"]["effort"] == "low"
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["properties"]) == set(VERDICT)
    assert fmt["schema"]["additionalProperties"] is False


def test_reply_is_parsed_and_priced(server):
    vlm = client()
    r = ask(vlm)
    assert r.value == ModelVerdict(**VERDICT)
    assert (r.input_tokens, r.output_tokens, r.stop_reason) == (1000, 100, "end_turn")
    in_price, out_price = price_for("claude-opus-5-5")
    assert r.cost_usd == pytest.approx((1000 * in_price + 100 * out_price) / 1e6)
    assert vlm.stats()["spent_usd"] == pytest.approx(r.cost_usd)


@pytest.mark.parametrize("body, error", [
    (message('{"is_anomaly": tr', "max_tokens"), "truncated"),
    (message("I cannot help with that.", "refusal"), "refusal"),
    (message(None, "refusal"), "refusal"),
    (message("not json at all"), "invalid_output"),
    (message('{"is_anomaly": true}'), "invalid_output"),
])
def test_unusable_reply_degrades_and_is_still_billed(server, body, error):
    server.body = body
    vlm = client()
    r = ask(vlm)
    assert (r.value, r.error) == (None, error)
    # The reply reports token usage, so it counts against the budget.
    assert r.cost_usd > 0
    assert vlm.stats()["spent_usd"] == pytest.approx(r.cost_usd)


def test_http_error_degrades_without_spend(server):
    server.status = 429
    server.body = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    vlm = client()
    r = ask(vlm)
    assert (r.value, r.error, r.cost_usd) == (None, "api_error:RateLimitError", 0.0)
    assert vlm.stats()["spent_usd"] == 0.0
    assert len(server.requests) == 1


def test_answer_is_the_last_text_block(server):
    server.body = message(None) | {"content": [
        {"type": "thinking", "thinking": "", "signature": "s"},
        {"type": "text", "text": '{"is_anom'},
        {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-4-8"}},
        {"type": "text", "text": json.dumps(VERDICT)},
    ]}
    r = ask(client())
    assert r.error is None, r.error
    assert r.value == ModelVerdict(**VERDICT)


def test_refusal_reason_and_usage_reach_the_call_log(server, tmp_path):
    server.body = message(None, "refusal") | {"stop_details": {"type": "refusal", "category": "cyber"}}
    vlm = VLMClient(VLMConfig(model="claude-opus-5-5", max_retries=0), call_log=tmp_path / "calls.jsonl")
    ask(vlm)
    rec = json.loads((tmp_path / "calls.jsonl").read_text(encoding="utf-8"))
    assert (rec["error"], rec["refusal_category"]) == ("refusal", "cyber")
    assert rec["input_tokens"] == 1000 and rec["cost_usd"] > 0
