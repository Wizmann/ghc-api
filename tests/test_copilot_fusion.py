import json
import time
from unittest import mock

import pytest

from ghc_api import fusion
from ghc_api.app import create_app
from ghc_api.cache import RequestCache
from ghc_api.routes import anthropic as anthropic_route
from ghc_api.routes import openai as openai_route
from ghc_api.sse.keepalive import BackgroundResult
from ghc_api.state import state


class _JsonResponse:
    def __init__(self, body, status_code=200):
        self._body = body
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self.text = json.dumps(body)
        self.content = self.text.encode("utf-8")
        self.headers = {"Content-Type": "application/json"}

    def json(self):
        return self._body

    def close(self):
        pass


CHAT_COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "model": "fusion-pick",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "pong"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
}

RESPONSES_BODY = {
    "id": "resp_1",
    "object": "response",
    "status": "completed",
    "model": "fusion-responses-only",
    "output": [{
        "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": "pong", "annotations": []}],
    }],
    "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
}


def _auto_body(model_id="fusion-pick", endpoints=("/chat/completions",), token="fusion-session-1", expires_in=86400):
    return {
        "session_token": token,
        "tier": "balance",
        "selected_model": {
            "id": model_id,
            "name": model_id,
            "supported_endpoints": list(endpoints),
            "capabilities": {"type": "chat", "supports": {"streaming": True, "tool_calls": True}},
        },
        "expires_at": int(time.time()) + expires_in,
        "selection_reason": "Copilot Fusion selected it.",
    }


class _Upstream:
    """Fake Copilot: answers /auto and inference, records every call."""

    def __init__(self, auto=None, inference=None):
        self.auto = auto or (lambda call: _JsonResponse(_auto_body()))
        self.inference = inference or (lambda call: _JsonResponse(CHAT_COMPLETION))
        self.calls = []

    def __call__(self, url, headers=None, json=None, data=None, **kwargs):
        body = json if json is not None else (__import__("json").loads(data) if data else None)
        call = {"url": url, "headers": dict(headers or {}), "body": body}
        self.calls.append(call)
        if url.endswith("/auto"):
            return self.auto(call)
        return self.inference(call)

    def auto_calls(self):
        return [c for c in self.calls if c["url"].endswith("/auto")]

    def inference_calls(self):
        return [c for c in self.calls if not c["url"].endswith("/auto")]


@pytest.fixture(autouse=True)
def _copilot_state(monkeypatch):
    fusion.clear_sessions()
    fusion.set_current_session(None)
    monkeypatch.setattr(state, "copilot_token", "copilot-test-token")
    monkeypatch.setattr(state, "token_expires_at", time.time() + 3600)
    monkeypatch.setattr(state, "copilot_api_base_url", "https://copilot.invalid")
    monkeypatch.setattr(state, "sse_keepalive_interval", 0)
    monkeypatch.setattr(state, "list_copilot_fusion_model", False)
    monkeypatch.setattr(state, "models", {"data": [
        {"id": "fusion-pick", "supported_endpoints": ["/chat/completions"], "capabilities": {"type": "chat"}},
        {"id": "plain-model", "supported_endpoints": ["/chat/completions"], "capabilities": {"type": "chat"}},
    ]})
    monkeypatch.setattr(openai_route, "cache", RequestCache())
    monkeypatch.setattr(anthropic_route, "cache", RequestCache())
    yield
    fusion.clear_sessions()
    fusion.set_current_session(None)


def _chat(client, model, text="Write a sorting function", history=()):
    messages = [*history, {"role": "user", "content": text}]
    return client.post("/v1/chat/completions", json={"model": model, "messages": messages})


def test_prompt_and_conversation_key_cover_all_request_shapes():
    chat = {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": "text", "text": "second"}]},
    ]}
    responses = {"input": [
        {"role": "user", "content": [{"type": "input_text", "text": "first"}]},
        {"role": "user", "content": "second"},
    ]}
    anthropic = {"system": "sys", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "first"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": "x"}, {"type": "text", "text": "second"}]},
    ]}
    for payload in (chat, responses, anthropic):
        assert fusion.routing_prompt(payload) == "second"
    assert fusion.conversation_key(chat, "u") == fusion.conversation_key(responses, "u")
    assert fusion.conversation_key(chat, "u") != fusion.conversation_key(chat, "other-user")
    assert fusion.routing_prompt({"input": "just text"}) == "just text"
    assert fusion.routing_prompt({"messages": []}) == "hi"


def test_chat_completions_routes_through_fusion_session():
    upstream = _Upstream()
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        resp = _chat(client, "copilot-fusion")

    assert resp.status_code == 200, resp.get_data(as_text=True)
    [auto] = upstream.auto_calls()
    assert auto["url"] == "https://copilot.invalid/auto"
    assert auto["body"] == {"fusion": True, "prompt": "Write a sorting function", "tier": "balance"}
    assert auto["headers"]["X-GitHub-Api-Version"] == fusion.FUSION_AUTO_API_VERSION
    assert "Copilot-Session-Token" not in auto["headers"]

    [inference] = upstream.inference_calls()
    assert inference["url"] == "https://copilot.invalid/chat/completions"
    assert inference["body"]["model"] == "fusion-pick"
    assert inference["headers"]["Copilot-Session-Token"] == "fusion-session-1"
    assert inference["headers"]["X-GitHub-Api-Version"] == fusion.FUSION_INFERENCE_API_VERSION
    assert inference["headers"]["Authorization"] == "Bearer copilot-test-token"


def test_conversation_reuses_session_and_new_conversation_is_routed_again():
    tokens = iter(["fusion-session-1", "fusion-session-2"])
    upstream = _Upstream(auto=lambda call: _JsonResponse(_auto_body(token=next(tokens))))
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        assert _chat(client, "copilot-fusion", "task A").status_code == 200
        history = [{"role": "user", "content": "task A"}, {"role": "assistant", "content": "pong"}]
        assert _chat(client, "copilot-fusion", "follow-up", history).status_code == 200
        assert _chat(client, "copilot-fusion-standard", "task B").status_code == 200

    assert [c["body"]["prompt"] for c in upstream.auto_calls()] == ["task A", "task B"]
    assert [c["headers"]["Copilot-Session-Token"] for c in upstream.inference_calls()] == [
        "fusion-session-1", "fusion-session-1", "fusion-session-2",
    ]


def test_expiring_session_is_renewed():
    tokens = iter(["old", "new"])
    upstream = _Upstream(auto=lambda call: _JsonResponse(_auto_body(token=next(tokens), expires_in=60)))
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        _chat(client, "copilot-fusion")
        _chat(client, "copilot-fusion")
    # expires_in is inside the renewal margin, so each request asks /auto again.
    assert len(upstream.auto_calls()) == 2
    assert upstream.inference_calls()[-1]["headers"]["Copilot-Session-Token"] == "new"


def test_plain_request_after_fusion_request_has_no_session_headers():
    upstream = _Upstream()
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        _chat(client, "copilot-fusion")
        _chat(client, "plain-model")

    plain = upstream.inference_calls()[-1]
    assert plain["body"]["model"] == "plain-model"
    assert "Copilot-Session-Token" not in plain["headers"]
    assert plain["headers"]["X-GitHub-Api-Version"] == state.api_version


def test_auto_failure_is_reported_without_fallback():
    upstream = _Upstream(auto=lambda call: _JsonResponse({"error": {"message": "Fusion is unavailable"}}, 403))
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        resp = _chat(client, "copilot-fusion")

    assert resp.status_code == 403
    error = resp.get_json()["error"]
    assert error["code"] == "copilot_fusion_unavailable"
    assert "Fusion is unavailable" in error["message"]
    assert upstream.inference_calls() == []


def test_responses_route_registers_unknown_selected_model():
    upstream = _Upstream(
        auto=lambda call: _JsonResponse(_auto_body("fusion-responses-only", ("/responses", "ws:/responses"))),
        inference=lambda call: _JsonResponse(RESPONSES_BODY),
    )
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        resp = client.post("/v1/responses", json={"model": "copilot-fusion", "input": "Reply pong."})

    assert resp.status_code == 200, resp.get_data(as_text=True)
    [inference] = upstream.inference_calls()
    assert inference["url"].endswith("/responses")
    assert inference["body"]["model"] == "fusion-responses-only"
    assert inference["headers"]["Copilot-Session-Token"] == "fusion-session-1"
    assert any(m["id"] == "fusion-responses-only" for m in state.models["data"])


def test_anthropic_messages_route_uses_fusion_session():
    upstream = _Upstream()
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        resp = client.post("/v1/messages", json={
            "model": "copilot-fusion",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Reply pong."}],
        })

    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert resp.get_json()["content"][0]["text"] == "pong"
    [inference] = upstream.inference_calls()
    assert inference["body"]["model"] == "fusion-pick"
    assert inference["headers"]["Copilot-Session-Token"] == "fusion-session-1"


def test_background_threads_inherit_the_request_session():
    from ghc_api.api_helpers import get_copilot_headers

    session = fusion.FusionSession("m", "fusion-bg", time.time() + 3600)
    fusion.set_current_session(session)
    try:
        headers = BackgroundResult(get_copilot_headers).get(timeout=5)
    finally:
        fusion.set_current_session(None)
    assert headers["Copilot-Session-Token"] == "fusion-bg"


def test_virtual_model_is_listed_only_when_enabled(monkeypatch):
    client = create_app().test_client()
    ids = [m["id"] for m in client.get("/v1/models").get_json()["data"]]
    assert "copilot-fusion" not in ids

    monkeypatch.setattr(state, "list_copilot_fusion_model", True)
    ids = [m["id"] for m in client.get("/v1/models").get_json()["data"]]
    assert "copilot-fusion" in ids
    assert client.get("/v1/models/copilot-fusion").status_code == 200


def test_chat_completions_prefers_responses_for_fusion_picks():
    # Some Fusion picks advertise /chat/completions but reject every request
    # there; /responses works, so Fusion chat goes through it when available.
    upstream = _Upstream(
        auto=lambda call: _JsonResponse(_auto_body("fusion-both", ("/chat/completions", "/responses"))),
        inference=lambda call: _JsonResponse(RESPONSES_BODY),
    )
    client = create_app().test_client()
    with mock.patch("requests.post", side_effect=upstream):
        resp = _chat(client, "copilot-fusion")

    assert resp.status_code == 200, resp.get_data(as_text=True)
    assert resp.get_json()["choices"][0]["message"]["content"] == "pong"
    [inference] = upstream.inference_calls()
    assert inference["url"].endswith("/responses")
    assert inference["body"]["model"] == "fusion-both"
    assert inference["headers"]["Copilot-Session-Token"] == "fusion-session-1"
