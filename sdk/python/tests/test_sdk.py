"""Unit tests for the Python SDK using httpx.MockTransport."""

import json

import httpx
import pytest

from aether import (
    AI,
    AetherClient,
    AetherConnectionError,
    AetherModelNotFoundError,
    AetherProviderUnavailableError,
    AetherValidationError,
    Behaviour,
    Persona,
)


def make_ai(handler, **kwargs):
    transport = httpx.MockTransport(handler)
    return AI(
        name="MathTutor",
        model="qwen2.5:0.5b",
        persona="You are a mathematics tutor.",
        capabilities=["explain", "calculate"],
        transport=transport,
        **kwargs,
    )


def test_chat_builds_expected_payload_and_returns_response():
    received = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        received.append(payload)
        return httpx.Response(
            200,
            json={
                "reply": "Differentiation measures rate of change.",
                "model": payload["model"],
                "session_id": payload["session_id"],
                "provider": "mock",
                "usage": {"prompt_tokens": 10, "completion_tokens": 7},
            },
        )

    ai = make_ai(handler, role="educator", behaviour=Behaviour(tone="patient", verbosity="concise"))
    response = ai.chat("Explain differentiation.")

    assert str(response) == "Differentiation measures rate of change."
    assert response.session_id.startswith("sess-")
    assert response.usage.prompt_tokens == 10
    assert ai.session_id == response.session_id
    assert received == [
        {
            "model": "qwen2.5:0.5b",
            "persona": {
                "name": "MathTutor",
                "role": "educator",
                "instructions": "You are a mathematics tutor.",
                "behaviour": {"tone": "patient", "verbosity": "concise"},
            },
            "capabilities": ["explain", "calculate"],
            "session_id": response.session_id,
            "message": "Explain differentiation.",
        }
    ]
    ai.close()


def test_chat_reuses_active_session_until_reset():
    seen_sessions = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen_sessions.append(payload["session_id"])
        return httpx.Response(
            200,
            json={
                "reply": "ok",
                "model": "qwen2.5:0.5b",
                "session_id": payload["session_id"],
                "provider": "mock",
            },
        )

    ai = make_ai(handler)
    ai.chat("first")
    ai.chat("second")
    assert seen_sessions[0] == seen_sessions[1]
    fresh = ai.new_session()
    ai.chat("third")
    assert seen_sessions[2] == fresh
    assert seen_sessions[2] != seen_sessions[0]
    ai.close()


def test_history_and_reset():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        session_id = "s1"
        if request.method == "POST":
            return httpx.Response(
                200,
                json={
                    "reply": "ok",
                    "model": "qwen2.5:0.5b",
                    "session_id": session_id,
                    "provider": "mock",
                },
            )
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"session_id": session_id, "messages": [{"role": "user", "content": "hi"}]},
            )
        return httpx.Response(200, json={"deleted": True})

    ai = make_ai(handler)
    assert ai.history() == []
    ai.chat("hi")
    messages = ai.history()
    assert len(messages) == 1
    assert messages[0].role == "user"
    ai.reset()
    assert ai.session_id is None
    assert ("GET", "/v1/sessions/s1") in calls
    assert ("DELETE", "/v1/sessions/s1") in calls
    ai.close()


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (400, "validation_error", AetherValidationError),
        (404, "model_not_found", AetherModelNotFoundError),
        (503, "provider_unavailable", AetherProviderUnavailableError),
    ],
)
def test_error_envelopes_map_to_typed_exceptions(status, code, expected):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status, json={"error": {"code": code, "message": "details", "details": None}}
        )

    ai = make_ai(handler)
    with pytest.raises(expected, match="details"):
        ai.chat("hello")
    ai.close()


def test_connection_error_is_typed():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    ai = make_ai(handler)
    with pytest.raises(AetherConnectionError, match="cannot reach"):
        ai.chat("hello")
    ai.close()


def test_local_configuration_validation():
    with pytest.raises(AetherValidationError, match="name"):
        AI(name="  ", model="m")
    with pytest.raises(AetherValidationError, match="model"):
        AI(name="Ada", model="")
    with pytest.raises(AetherValidationError, match="capabilities"):
        AI(name="Ada", model="m", capabilities=[""])
    with pytest.raises(AetherValidationError, match="verbosity"):
        AI(name="Ada", model="m", behaviour=Behaviour(verbosity="verbose"))
    with pytest.raises(AetherValidationError, match="message"):
        make_ai(lambda r: httpx.Response(200)).chat("   ")


def test_persona_object_is_accepted():
    received = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content)["persona"])
        return httpx.Response(
            200,
            json={"reply": "ok", "model": "m", "session_id": "s", "provider": "mock"},
        )

    ai = AI(
        name="DefaultName",
        model="m",
        persona=Persona(name="CustomName", instructions="Follow the rules."),
        transport=httpx.MockTransport(handler),
    )
    ai.chat("hi")
    assert received[0] == {"name": "CustomName", "instructions": "Follow the rules."}
    ai.close()


def test_client_validation():
    with pytest.raises(AetherValidationError):
        AetherClient(base_url="")
    with pytest.raises(AetherValidationError):
        AetherClient(timeout=0)
