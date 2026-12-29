//! Optional live integration test against a real Ollama server.
//!
//! Run explicitly with:
//! `cargo test --test live_ollama -- --ignored --nocapture`
//!
//! Override the model via `AETHER_TEST_MODEL` and the server via
//! `AETHER_OLLAMA_URL`. If Ollama is unavailable, the test reports a skip
//! instead of failing; the mock-based tests cover infrastructure behaviour
//! offline.

use std::time::Duration;

use aether_runtime::{ChatRequest, Persona, ProviderKind, RuntimeConfig, RuntimeState};

#[tokio::test]
#[ignore = "requires a running Ollama server and a pulled model"]
async fn live_ollama_chat_end_to_end() {
    let ollama_url =
        std::env::var("AETHER_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
    let model = std::env::var("AETHER_TEST_MODEL").unwrap_or_else(|_| "qwen2.5:0.5b".into());

    let probe = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
        .unwrap();
    if probe
        .get(format!("{}/api/tags", ollama_url.trim_end_matches('/')))
        .send()
        .await
        .is_err()
    {
        eprintln!("skipping live Ollama test: {ollama_url} is unreachable");
        return;
    }

    let config = RuntimeConfig {
        ollama_url,
        provider: ProviderKind::Ollama,
        request_timeout: Duration::from_secs(120),
        ..RuntimeConfig::default()
    };
    let state = RuntimeState::from_config(&config);

    let request = ChatRequest {
        model: model.clone(),
        persona: Some(Persona {
            name: Some("ShortResponder".into()),
            instructions: Some("Answer in one short sentence.".into()),
            ..Persona::default()
        }),
        capabilities: vec!["explain".into()],
        session_id: None,
        message: "What is the derivative of x squared?".into(),
    };

    let response = state
        .engine()
        .chat(state.sessions(), request)
        .await
        .unwrap_or_else(|err| panic!("live Ollama request failed for model '{model}': {err}"));

    assert_eq!(response.provider, "ollama");
    assert_eq!(response.model, model);
    assert!(
        !response.reply.trim().is_empty(),
        "model returned empty reply"
    );
    assert!(response.session_id.starts_with("sess-"));

    let history = state
        .sessions()
        .history(&response.session_id)
        .await
        .unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].content, "What is the derivative of x squared?");
    assert_eq!(history[1].content, response.reply);
}
