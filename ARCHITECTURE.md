# AETHER Core Architecture (v0.1.0)

## Goals

AETHER separates *what an AI is* (persona + configuration) and *what has been said* (conversation context) from *how a model is reached* (model provider). Programmers express an AI through the Python SDK; the Rust runtime owns the lifecycle, validation, context assembly and provider communication.

```text
 Python process                         Rust runtime (aether-runtime)              External
 ┌──────────────────┐   HTTP/JSON       ┌───────────────────────────────────┐     ┌────────┐
 │ AI (aether.ai)   │ ───────────────► │ Axum server (server.rs)           │     │ Ollama │
 │ AetherClient     │ ◄─────────────── │   ↓ ApiError / ChatResponse        │ ──► │ /api/  │
 └──────────────────┘                  │ InferenceEngine (engine.rs)       │     │  chat  │
                                       │   ├─ Persona::compile (persona.rs)│     └────────┘
                                       │   ├─ ContextAssembler (context.rs)│
                                       │   ├─ SessionStore (context.rs)    │
                                       │   └─ ModelProvider trait          │
                                       │       ├─ OllamaProvider           │
                                       │       └─ MockProvider (test stub) │
                                       └───────────────────────────────────┘
```

## Request lifecycle

1. **SDK validation** (`sdk/python/aether/ai.py`): the `AI` constructor validates name, model, persona, role, behaviour and capability labels locally. `AI.chat()` generates or reuses a `session_id` and sends a single JSON POST to `/v1/chat`.
2. **Runtime validation** (`src/models.rs`, `src/persona.rs`, `src/context.rs`): Axum deserializes `ChatRequest`; `validate()` checks field lengths, non-blank text, capability metadata and session ID format before any provider call. Invalid configurations return HTTP 400 with a field-level `validation_error`.
3. **Persona compilation** (`src/persona.rs`): `Persona` (name, role, instructions, behaviour) is compiled into a single provider-neutral system instruction string. Persona has no knowledge of Ollama or any model format. Capabilities are *not* part of the compiled instructions or executed.
4. **Context assembly** (`src/context.rs`): `SessionStore` returns stored user/assistant messages for the session (without holding the lock during generation). `ContextAssembler` builds `[system, ...bounded history, user]` with at most `context_limit` messages, trimming oldest turns and avoiding an orphaned leading assistant message.
5. **Provider invocation** (`src/provider/`): `ModelProvider::generate` receives a `GenerationRequest { model, messages }`. `OllamaProvider` posts to `{ollama_url}/api/chat` with `"stream": false` and decodes the reply plus optional token counts. The model name always comes from the request; nothing is hardcoded in the runtime.
6. **Session update and response** (`src/engine.rs`): on success, the user and assistant messages are appended to the session (bounded by the configured context limit) and a `ChatResponse` is returned. Provider failures leave the session unchanged.
7. **Error translation** (`src/error.rs`): `ProviderError` maps to `ApiError` (503 unavailable, 404 model not found, 502 provider failure) and is rendered as `{"error": {"code", "message", "details"}}`. The Python client maps these codes to typed exceptions.

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `src/config.rs` | Parse and validate CLI/env configuration; define `ProviderKind` and usage text. |
| `src/main.rs` | Initialize logging, build state, bind server, handle SIGINT/SIGTERM graceful shutdown. |
| `src/lib.rs` | Public API exports for embedders and integration tests. |
| `src/server.rs` | Axum routes (`/health`, `/v1/chat`, session GET/DELETE), fallback 404 handler. |
| `src/state.rs` | `Arc`-shared `RuntimeState` owning config, engine, session store and provider. |
| `src/engine.rs` | Orchestrate one chat turn; generate collision-resistant session IDs. |
| `src/persona.rs` | Provider-independent persona and behaviour types + deterministic compiler. |
| `src/context.rs` | `Session`, `SessionStore` (Tokio mutex over in-memory map), `ContextAssembler`. |
| `src/models.rs` | Serde DTOs for HTTP requests and responses + request validation. |
| `src/error.rs` | `ValidationError`, `ApiError`, `IntoResponse` JSON envelope. |
| `src/provider/mod.rs` | `Role`, `Message`, `GenerationRequest`, `GenerationResponse`, `ProviderError`, `ModelProvider`. |
| `src/provider/ollama.rs` | Ollama HTTP implementation; maps transport/HTTP/decode failures. |
| `src/provider/mock.rs` | Deterministic echo stub for automated tests and `--provider mock`. |

## Key design decisions

- **Object-safe provider trait without extra macros**: `ModelProvider::generate` returns a boxed `Send` future (`GenerationFuture<'a>`). This allows `Arc<dyn ModelProvider>` dynamic dispatch while avoiding an `async_trait` dependency.
- **Lazy provider connection**: the runtime starts successfully when Ollama is down. Readiness/liveness are separated: `/health` reports the runtime process; generation failures surface `provider_unavailable` (503).
- **Persona independent of provider**: compilation yields plain text system instructions and provider-neutral `Message` values, so adding another provider requires no persona changes.
- **No lock across awaits**: `SessionStore::history` clones the history and releases the Tokio mutex before awaiting the provider; `append_turn` locks briefly afterwards.
- **In-memory sessions only**: v0.1 explicitly does not implement persistence or long-term memory. Messages are bounded to prevent unbounded process memory growth.
- **Context limit semantics**: `context_limit` is the maximum number of messages sent in a single provider request, including the system message and the new user message. Session history is capped at `context_limit - 2` messages. Token-aware budgeting is a future concern.
- **Minimal dependencies**: no CLI framework, no async-trait macro crate, no vector database, no UUID crate — standard library plus the crates listed in `README.md`.

## Extension points for later versions

- Additional providers implement `ModelProvider` and register in `RuntimeState::from_config`.
- Function/tool execution (v0.2) should sit between context assembly and provider invocation, with an explicit allowlist/sandbox policy; v0.1 has no tool execution surface.
- Persistent sessions could replace `SessionStore`'s in-memory `HashMap` behind the same async interface.
- Token-aware context budgeting can replace the message-count heuristic inside `ContextAssembler`.

## Non-goals for v0.1

Executable capabilities/tools, shell execution, persistent memory, neural network implementation, streaming responses, authentication/TLS, model hosting, multi-provider routing.
