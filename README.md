# AETHER Core

**Version 0.1.0 — first working foundation**

AETHER Core is a universal AI runtime with a Rust service and a Python developer SDK. Programmers define an AI through a small Python API; AETHER handles model communication, persona compilation, bounded conversation context and inference orchestration.

This release is a foundation: Ollama is the first model provider, sessions live in memory, and capabilities are descriptive metadata only.

## What works in v0.1

- Rust runtime (`aether-runtime`) built with Axum, Tokio, Reqwest and Serde.
- Provider-neutral `ModelProvider` trait with an Ollama implementation (`/api/chat`) and an explicit deterministic `mock` provider for offline development and tests.
- Persona configuration (name, role, instructions, tone, verbosity, formality, constraints) compiled into provider-independent system instructions.
- In-memory conversation sessions with bounded context assembly and configurable context limit.
- Python SDK (`from aether import AI`) using `httpx`, with typed exceptions, session continuity, history inspection and reset.
- Structured JSON errors, health check, graceful shutdown, configuration validation, and graceful handling of an unavailable Ollama service.

## Repository layout

```text
aether-core/
├── Cargo.toml                       # Rust crate manifest and dependencies
├── src/                             # Rust runtime library + binary
│   ├── main.rs                      # CLI entry point and shutdown lifecycle
│   ├── lib.rs                       # Public module exports
│   ├── config.rs                    # CLI/env configuration and validation
│   ├── error.rs                     # ValidationError and structured ApiError
│   ├── models.rs                    # HTTP request/response DTOs
│   ├── persona.rs                   # Persona/Behaviour compilation
│   ├── context.rs                   # Sessions, context assembly, limits
│   ├── engine.rs                    # Inference orchestration
│   ├── state.rs                     # Shared runtime state and provider wiring
│   ├── server.rs                    # Axum router and handlers
│   └── provider/
│       ├── mod.rs                   # ModelProvider trait and messages
│       ├── ollama.rs                # Ollama HTTP provider
│       └── mock.rs                  # Deterministic test/offline stub
├── tests/                           # Rust integration tests
├── sdk/python/                      # Python SDK and tests
│   ├── aether/
│   └── tests/
├── examples/tutor.py                # Minimal developer example
├── ARCHITECTURE.md
├── CONTRIBUTING.md
└── LICENSE
```

## Dependencies

**Rust runtime** (see `Cargo.toml`):

| Crate | Purpose |
| --- | --- |
| `axum` | HTTP router and handlers |
| `tokio` | Async runtime, networking, signals, synchronization |
| `reqwest` | HTTP client for Ollama (`rustls-tls`, no OpenSSL system dependency) |
| `serde`, `serde_json` | JSON serialization/deserialization |
| `tracing`, `tracing-subscriber` | Lifecycle and request logging |

**Python SDK** (see `sdk/python/pyproject.toml`):

| Package | Purpose |
| --- | --- |
| `httpx` | HTTP communication with the local runtime |

Test-only Python dependency: `pytest`. No model-specific packages are hardcoded into the runtime.

## Build and run

Requires a stable Rust toolchain and Python 3.9+.

```bash
# 1. Build the runtime
cargo build

# 2. Start the runtime (real Ollama provider by default)
cargo run -- --port 8080

# Or run offline with the clearly-labelled deterministic stub:
cargo run -- --provider mock --port 8080

# 3. Install SDK dependencies
python3 -m pip install -e sdk/python
python3 -m pip install pytest

# 4. Run the example
python3 examples/tutor.py
```

For a real model, start Ollama and pull a model first, for example:

```bash
ollama serve
ollama pull qwen2.5:0.5b
```

The runtime does not contact Ollama at startup. If Ollama is unavailable, `/health` still reports the runtime as alive, and chat requests return HTTP 503 with `error.code = "provider_unavailable"`.

### Configuration

CLI flags override environment variables, which override defaults:

| CLI flag | Environment variable | Default | Description |
| --- | --- | --- | --- |
| `--host` | `AETHER_HOST` | `127.0.0.1` | Bind interface |
| `--port` | `AETHER_PORT` | `8080` | Bind port |
| `--ollama-url` | `AETHER_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL |
| `--provider` | `AETHER_PROVIDER` | `ollama` | `ollama` or `mock` |
| `--context-limit` | `AETHER_CONTEXT_LIMIT` | `20` | Max messages per model request (2–512) |
| `--timeout-secs` | `AETHER_TIMEOUT_SECS` | `120` | Provider request timeout |

The Python SDK reads `AETHER_RUNTIME_URL` (default `http://127.0.0.1:8080`).

## Python SDK usage

```python
from aether import AI

tutor = AI(
    name="MathTutor",
    model="qwen2.5:0.5b",
    persona="You are a mathematics tutor.",
    capabilities=["explain", "calculate"],
)

response = tutor.chat("Explain differentiation.")
print(response)          # prints the reply text
print(response.session_id)

# The same AI reuses its conversation session on subsequent calls.
follow_up = tutor.chat("Give me an example.")
print(follow_up)

# Inspect or clear the in-memory conversation history.
print(tutor.history())
tutor.reset()
```

Structured persona configuration is also accepted:

```python
from aether import AI, Behaviour, Persona

tutor = AI(
    name="MathTutor",
    model="qwen2.5:0.5b",
    persona=Persona(
        role="educator",
        instructions="You are a mathematics tutor.",
        behaviour=Behaviour(tone="patient", verbosity="concise",
                            constraints=["Show each step."]),
    ),
    capabilities=["explain"],
)
```

## HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Runtime liveness, version and active provider |
| `POST` | `/v1/chat` | Compile persona, assemble context, generate one turn |
| `GET` | `/v1/sessions/{session_id}` | Inspect stored conversation messages |
| `DELETE` | `/v1/sessions/{session_id}` | Remove a session |

`POST /v1/chat` body:

```json
{
  "model": "qwen2.5:0.5b",
  "persona": {
    "name": "MathTutor",
    "role": "educator",
    "instructions": "You are a mathematics tutor.",
    "behaviour": { "tone": "patient", "verbosity": "concise" }
  },
  "capabilities": ["explain", "calculate"],
  "session_id": "optional-existing-session",
  "message": "Explain differentiation."
}
```

Response:

```json
{
  "reply": "Differentiation finds the rate of change of a function.",
  "model": "qwen2.5:0.5b",
  "session_id": "sess-...",
  "provider": "ollama",
  "usage": { "prompt_tokens": 42, "completion_tokens": 14 }
}
```

Errors use a consistent envelope:

```json
{
  "error": {
    "code": "provider_unavailable",
    "message": "cannot communicate with Ollama at ...",
    "details": null
  }
}
```

Error codes: `validation_error` (400), `model_not_found` (404), `session_not_found` (404), `not_found` (404), `provider_unavailable` (503), `provider_error` (502), `internal_error` (500).

## Tests

```bash
# Rust unit + mock-provider integration tests
cargo test

# Optional live Ollama integration test (skips gracefully if Ollama is down)
cargo test --test live_ollama -- --ignored --nocapture

# Python SDK unit + integration tests (integration starts the compiled binary)
cargo build
PYTHONPATH=sdk/python python3 -m pytest sdk/python/tests -v
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for design details and [CONTRIBUTING.md](CONTRIBUTING.md) for development conventions.

## Known limitations (v0.1)

- **Capabilities are descriptive metadata only.** No function registration, tool calling or shell execution exists; that is planned for v0.2.
- **No persistent memory.** Sessions are in-memory and disappear when the runtime stops. No long-term memory, retrieval or vector store is implemented.
- **Context limit is message-count based**, not token-budget based. History is trimmed by dropping the oldest turns while keeping the newest user message and system instructions.
- **Single-turn generation only.** Streaming, tool use, embeddings, function calling, multi-provider routing and authentication are not implemented.
- **Local-only HTTP API.** The runtime binds to `127.0.0.1` by default and has no TLS or authentication layer.
- **Mock provider is a test stub**, not an AI model or neural network.
