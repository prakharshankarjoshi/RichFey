"""Integration tests driving a real compiled AETHER runtime with --provider mock."""

import contextlib
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Iterator, Optional

import httpx
import pytest

from aether import AI, AetherClient, AetherValidationError, Behaviour

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BINARY = REPO_ROOT / "target" / "debug" / "aether-runtime"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def _running_runtime(context_limit: Optional[int] = None) -> Iterator[str]:
    binary = Path(os.environ.get("AETHER_TEST_BINARY", DEFAULT_BINARY))
    if not binary.is_file():
        pytest.skip(f"compiled runtime not found at {binary}; run `cargo build` first")

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    args = [str(binary), "--provider", "mock", "--port", str(port)]
    if context_limit is not None:
        args.extend(["--context-limit", str(context_limit)])

    process = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if process.poll() is not None:
                out, err = process.communicate()
                pytest.fail(f"runtime exited early: {out.decode()} {err.decode()}")
            try:
                if httpx.get(f"{url}/health", timeout=0.3).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.05)
        else:
            pytest.fail("runtime did not become healthy within 10 seconds")
        yield url
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


@pytest.fixture(scope="module")
def runtime_url() -> Iterator[str]:
    with _running_runtime() as url:
        yield url


@pytest.fixture(scope="module")
def limited_runtime_url() -> Iterator[str]:
    with _running_runtime(context_limit=4) as url:
        yield url


def test_health_endpoint(runtime_url):
    with AetherClient(runtime_url) as client:
        health = client.health()
    assert health["status"] == "ok"
    assert health["provider"] == "mock"
    assert health["version"] == "0.1.0"


def test_python_ai_to_rust_runtime_to_mock_provider(runtime_url):
    with AI(
        name="MathTutor",
        model="qwen2.5:0.5b",
        persona="You are a mathematics tutor.",
        role="educator",
        behaviour=Behaviour(tone="patient", verbosity="concise"),
        capabilities=["explain", "calculate"],
        runtime_url=runtime_url,
    ) as tutor:
        first = tutor.chat("Explain differentiation.")
        assert first.provider == "mock"
        assert first.model == "qwen2.5:0.5b"
        assert str(first) == "[mock:qwen2.5:0.5b] Explain differentiation."

        second = tutor.chat("Give an example.")
        assert second.session_id == first.session_id
        assert str(second) == "[mock:qwen2.5:0.5b] Give an example."

        history = tutor.history()
        assert [m.role for m in history] == ["user", "assistant", "user", "assistant"]
        assert history[0].content == "Explain differentiation."
        assert history[3].content == str(second)

        tutor.reset()
        assert tutor.session_id is None
        assert tutor.history() == []


def test_context_limit_is_enforced_on_stored_history(limited_runtime_url):
    with AI(name="Ada", model="test-model", runtime_url=limited_runtime_url) as ai:
        for i in range(6):
            ai.chat(f"turn-{i}")
        history = ai.history()
        assert len(history) <= 2  # context_limit=4 => system + 2 history + new user
        assert history[-1].content == "[mock:test-model] turn-5"


def test_server_side_validation_error(runtime_url):
    with AetherClient(runtime_url) as client:
        with pytest.raises(AetherValidationError, match="model"):
            client.chat({"model": "", "message": "hello"})
