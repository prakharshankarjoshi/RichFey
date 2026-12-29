# Contributing to AETHER Core

Thank you for helping build the AETHER foundation. v0.1 is intentionally small: prioritize correctness, modularity, clear interfaces and maintainability over feature breadth.

## Development setup

Requirements: stable Rust toolchain, Python 3.9+, and (for live model testing) Ollama.

```bash
cargo build
cargo test
python3 -m pip install -e sdk/python pytest
PYTHONPATH=sdk/python python3 -m pytest sdk/python/tests -v
```

To exercise a real model:

```bash
ollama pull qwen2.5:0.5b
cargo run -- --provider ollama
PYTHONPATH=sdk/python python3 examples/tutor.py
# Or run the ignored live integration test:
cargo test --test live_ollama -- --ignored --nocapture
```

Infrastructure tests must never require Ollama. Use `MockProvider`, a local fake Axum HTTP server, or `httpx.MockTransport` for tests.

## Code conventions

- **Rust**: idiomatic, modular files; keep each module focused. Document public types, fields and functions with `///` doc comments. Avoid `unwrap()` in request-handling paths; use typed errors (`ValidationError`, `ApiError`, `ProviderError`). Never hold a `std::sync::MutexGuard` or Tokio lock across `.await`.
- **Python**: type-annotated, dataclass-based data types, docstrings on public classes and methods. Validate user configuration early and raise typed `AetherError` subclasses.
- **Dependencies**: add only when they solve a real problem; prefer the standard library (for example, explicit boxed futures instead of an `async_trait` dependency).
- **Source size**: split new functionality into modules rather than growing monolithic files.

## Boundaries to respect

- Capabilities are descriptive metadata in v0.1 — do not add tool registration or execution.
- Do not silently execute shell commands or expose unrestricted tool execution.
- Do not add fake/persistent memory or claim a neural network exists in this repository.
- Do not hardcode a specific model name in the runtime; models are caller-supplied.
- Clearly label `MockProvider` as a deterministic test stub, not an AI.

## Testing checklist for changes

1. `cargo fmt --check` and `cargo clippy --all-targets` (if available).
2. `cargo test` (unit + HTTP integration with mock provider) passes.
3. `PYTHONPATH=sdk/python python3 -m pytest sdk/python/tests -v` passes.
4. New public interfaces have doc comments and unit tests; API changes have HTTP/SDK integration tests.
5. Update `README.md` and `ARCHITECTURE.md` when behaviour, endpoints or configuration change.

## Submitting changes

Keep commits focused and describe the motivation, the API surface affected, and the exact test commands you ran. Note explicitly if a change requires a running Ollama service.

## License

By contributing, you agree that your contributions are licensed under the MIT License (see `LICENSE`).
