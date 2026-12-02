import copy
import json
import time
from unittest import mock

import pytest
from flask import Flask

from ghc_api.cache import RequestCache
from ghc_api.routes import anthropic
from ghc_api.state import state
from ghc_api.translator import translate_anthropic_to_openai, translate_tool_result_content


IMAGE = {"type": "image", "source": {
    "type": "base64", "media_type": "image/png", "data": "AAAA",
}}
URL_IMAGE = {"type": "image", "source": {
    "type": "url", "url": "https://example.test/image.png",
}}
EXPECTED_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


def conversation(stream=False):
    return {
        "model": "gemini-4-neon",
        "max_tokens": 64,
        "stream": stream,
        "messages": [
            {"role": "user", "content": "Show me the screenshot"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"file_path": "a.png"}},
                {"type": "tool_use", "id": "call_2", "name": "Read", "input": {"file_path": "b.txt"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call_1", "content": [
                    {"type": "text", "text": "Screenshot:"}, IMAGE,
                    {"type": "tool_reference", "tool_name": "Read"},
                ]},
                {"type": "tool_result", "tool_use_id": "call_2", "content": [
                    {"type": "text", "text": "First"}, {"type": "text", "text": "Second"},
                ]},
            ]},
        ],
    }


def test_translates_mixed_parallel_tool_results_without_mutating_history():
    payload = conversation()
    original = copy.deepcopy(payload)
    messages = translate_anthropic_to_openai(payload)["messages"]
    assert messages[-2] == {
        "role": "tool", "tool_call_id": "call_1", "content": [
            {"type": "text", "text": "Screenshot:"}, EXPECTED_IMAGE,
            {"type": "text", "text": "Loaded tool: Read"},
        ],
    }
    assert messages[-1] == {"role": "tool", "tool_call_id": "call_2", "content": "First\n\nSecond"}
    assert payload == original


def test_url_images_and_unknown_blocks_never_leave_invalid_part_types():
    result = translate_tool_result_content([
        URL_IMAGE, {"type": "unknown", "value": 42}, {"type": "image", "source": {"type": "unknown"}},
        {"type": "image_url", "image_url": {}}, {"type": "text", "text": None},
    ])
    assert result[0] == {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}
    assert [part["type"] for part in result] == ["image_url", "text", "text", "text", "text"]
    assert json.loads(result[1]["text"]) == {"type": "unknown", "value": 42}
    assert json.loads(result[2]["text"]) == {"type": "image", "source": {"type": "unknown"}}
    assert json.loads(result[3]["text"]) == {"type": "image_url", "image_url": {}}
    assert json.loads(result[4]["text"]) == {"type": "text", "text": None}


def test_text_and_user_image_translation():
    with mock.patch.object(state, "tool_result_suffix_remove", [" suffix"]):
        assert translate_tool_result_content("hello suffix") == "hello"
        assert translate_tool_result_content([{"type": "text", "text": "hello suffix"}]) == "hello"
    assert translate_tool_result_content([]) == ""
    assert translate_tool_result_content(None) == ""
    payload = {"model": "gemini-4-neon", "messages": [{"role": "user", "content": [URL_IMAGE]}]}
    assert translate_anthropic_to_openai(payload)["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}
    ]


def test_nested_vision_detection_including_direct_and_responses():
    assert anthropic._anthropic_messages_have_vision(conversation()["messages"])
    doc = [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "document"}]},
    ]}]
    assert not anthropic._anthropic_messages_have_vision(doc)
    assert anthropic._anthropic_messages_have_vision(doc, include_document=True)
    assert not anthropic._anthropic_messages_have_vision([{"role": "user", "content": "text"}])


class UpstreamResponse:
    status_code = 200
    ok = True
    text = ""

    def json(self):
        return {
            "id": "chatcmpl-test", "model": "gemini-4-neon",
            "choices": [{"message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }

    def iter_lines(self):
        chunks = [
            {"id": "chatcmpl-test", "model": "gemini-4-neon", "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": "Done"}, "finish_reason": None}]},
            {"id": "chatcmpl-test", "model": "gemini-4-neon", "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        for chunk in chunks:
            yield ("data: " + json.dumps(chunk)).encode()
            yield b""
        yield b"data: [DONE]"

    def close(self):
        pass


@pytest.mark.parametrize("stream", [False, True])
def test_translated_route_sends_compatible_image_and_vision_header(stream):
    payload = conversation(stream)
    app = Flask(__name__)
    cache = RequestCache()
    with mock.patch.object(anthropic, "cache", cache), \
         mock.patch.object(anthropic, "get_copilot_headers", return_value={"Copilot-Vision-Request": "true"}) as headers, \
         mock.patch.object(anthropic, "get_copilot_base_url", return_value="https://copilot.invalid"), \
         mock.patch.object(anthropic.requests, "post", return_value=UpstreamResponse()) as post, \
         mock.patch.object(state, "sse_keepalive_interval", 0), \
         mock.patch.object(state, "max_connection_retries", 0):
        with app.test_request_context("/v1/messages", method="POST"):
            response = anthropic.handle_translated_request(
                payload, "req-test", time.time(), payload["model"], payload["model"], payload, {}
            )
            body = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Done" in body
    headers.assert_called_once_with(True)
    request = post.call_args.kwargs
    assert request["headers"]["Copilot-Vision-Request"] == "true"
    tool_results = [m for m in request["json"]["messages"] if m["role"] == "tool"]
    assert tool_results[0]["content"][1] == EXPECTED_IMAGE
    assert all(part["type"] in ("text", "image_url") for part in tool_results[0]["content"])
