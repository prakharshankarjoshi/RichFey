//! End-to-end HTTP API tests using a deterministic mock provider.

use std::sync::{Arc, Mutex};

use aether_runtime::provider::mock::MockProvider;
use aether_runtime::provider::ollama::OllamaProvider;
use aether_runtime::{
    build_router, GenerationFuture, GenerationRequest, GenerationResponse, HealthResponse,
    ModelProvider, ProviderError, RuntimeConfig, RuntimeState,
};
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

struct TestServer {
    base_url: String,
    shutdown: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(state: Arc<RuntimeState>) -> Self {
        let app = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await
                .unwrap();
        });
        Self {
            base_url: format!("http://{addr}"),
            shutdown: Some(tx),
            handle,
        }
    }

    async fn stop(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        self.handle.await.unwrap();
    }
}

fn mock_state() -> Arc<RuntimeState> {
    let config = RuntimeConfig {
        provider: aether_runtime::ProviderKind::Mock,
        ..RuntimeConfig::default()
    };
    Arc::new(RuntimeState::new(config, Arc::new(MockProvider::new())))
}

#[tokio::test]
async fn health_endpoint_returns_liveness_and_provider() {
    let server = TestServer::start(mock_state()).await;
    let client = Client::new();
    let response = client
        .get(format!("{}/health", server.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: HealthResponse = response.json().await.unwrap();
    assert_eq!(body.status, "ok");
    assert_eq!(body.version, "0.1.0");
    assert_eq!(body.provider, "mock");
    server.stop().await;
}

#[tokio::test]
async fn chat_returns_reply_and_preserves_session_history() {
    let server = TestServer::start(mock_state()).await;
    let client = Client::new();
    let url = format!("{}/v1/chat", server.base_url);

    let first: Value = client
        .post(&url)
        .json(&json!({
            "model": "test-model",
            "persona": {
                "name": "MathTutor",
                "role": "educator",
                "instructions": "You are a mathematics tutor.",
                "behaviour": { "tone": "patient", "verbosity": "concise" }
            },
            "capabilities": ["explain", "calculate"],
            "message": "Explain differentiation."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(first["reply"], "[mock:test-model] Explain differentiation.");
    assert_eq!(first["model"], "test-model");
    assert_eq!(first["provider"], "mock");
    let session_id = first["session_id"].as_str().unwrap().to_string();
    assert!(session_id.starts_with("sess-"));

    let second: Value = client
        .post(&url)
        .json(&json!({
            "model": "test-model",
            "session_id": session_id,
            "message": "Give an example."
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(second["session_id"], session_id);
    assert_eq!(second["reply"], "[mock:test-model] Give an example.");

    let history: Value = client
        .get(format!("{}/v1/sessions/{session_id}", server.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(history["messages"].as_array().unwrap().len(), 4);
    assert_eq!(
        history["messages"][0]["content"],
        "Explain differentiation."
    );
    assert_eq!(
        history["messages"][3]["content"],
        "[mock:test-model] Give an example."
    );

    let deleted: Value = client
        .delete(format!("{}/v1/sessions/{session_id}", server.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(deleted["deleted"], true);
    assert_eq!(
        client
            .get(format!("{}/v1/sessions/{session_id}", server.base_url))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::NOT_FOUND
    );
    server.stop().await;
}

#[tokio::test]
async fn validation_failures_return_structured_errors() {
    let server = TestServer::start(mock_state()).await;
    let client = Client::new();
    let url = format!("{}/v1/chat", server.base_url);

    let cases = vec![
        (json!({"model": "", "message": "hi"}), "validation_error"),
        (json!({"model": "m", "message": "  "}), "validation_error"),
        (
            json!({"model": "m", "message": "hi", "persona": {"name": "  "}}),
            "validation_error",
        ),
        (
            json!({"model": "m", "message": "hi", "capabilities": [""]}),
            "validation_error",
        ),
    ];

    for (body, expected_code) in cases {
        let response = client.post(&url).json(&body).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error: Value = response.json().await.unwrap();
        assert_eq!(error["error"]["code"], expected_code);
        assert!(error["error"]["details"]["field"].is_string());
    }

    let malformed = client
        .post(&url)
        .body("{not json")
        .header("content-type", "application/json")
        .send()
        .await
        .unwrap();
    assert_eq!(malformed.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        malformed.json::<Value>().await.unwrap()["error"]["code"],
        "validation_error"
    );

    let unknown = client
        .get(format!("{}/does-not-exist", server.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        unknown.json::<Value>().await.unwrap()["error"]["code"],
        "not_found"
    );
    server.stop().await;
}

/// Captures the exact prompt assembled by the engine for assertions.
struct RecordingProvider {
    last_request: Mutex<Option<GenerationRequest>>,
}

impl ModelProvider for RecordingProvider {
    fn name(&self) -> &'static str {
        "recording"
    }

    fn generate<'a>(&'a self, request: GenerationRequest) -> GenerationFuture<'a> {
        Box::pin(async move {
            *self.last_request.lock().unwrap() = Some(request.clone());
            Ok(GenerationResponse {
                content: "recorded reply".into(),
                prompt_tokens: Some(12),
                completion_tokens: Some(3),
            })
        })
    }
}

#[tokio::test]
async fn persona_and_bounded_context_are_assembled_independently_of_provider() {
    let config = RuntimeConfig {
        context_limit: 4,
        ..RuntimeConfig::default()
    };
    let provider = Arc::new(RecordingProvider {
        last_request: Mutex::new(None),
    });
    let state = Arc::new(RuntimeState::new(config, provider.clone()));
    let server = TestServer::start(state).await;
    let client = Client::new();
    let url = format!("{}/v1/chat", server.base_url);

    for message in ["one", "two", "three", "four"] {
        let body: Value = client
            .post(&url)
            .json(&json!({
                "model": "any-model",
                "session_id": "conversation-1",
                "persona": {
                    "name": "Ada",
                    "instructions": "Be precise.",
                    "behaviour": { "verbosity": "concise" }
                },
                "message": message
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(body["usage"]["prompt_tokens"], 12);
        assert_eq!(body["usage"]["completion_tokens"], 3);
    }

    let captured = provider.last_request.lock().unwrap().clone().unwrap();
    assert_eq!(captured.messages.len(), 4);
    assert!(captured.messages[0].content.contains("You are Ada."));
    assert!(captured.messages[0].content.contains("Be precise."));
    assert!(captured.messages[0]
        .content
        .contains("Keep responses concise."));
    assert_eq!(captured.messages[1].content, "three");
    assert_eq!(captured.messages[2].content, "recorded reply");
    assert_eq!(captured.messages[3].content, "four");
    server.stop().await;
}

#[tokio::test]
async fn unavailable_ollama_returns_503_gracefully() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .unwrap();
    let provider = Arc::new(OllamaProvider::new(
        format!("http://127.0.0.1:{port}"),
        client,
    ));
    let state = Arc::new(RuntimeState::new(RuntimeConfig::default(), provider));
    let server = TestServer::start(state).await;

    let http = Client::new();
    let response = http
        .post(format!("{}/v1/chat", server.base_url))
        .json(&json!({"model": "qwen2.5:0.5b", "message": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], "provider_unavailable");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Ollama"));

    // Health still reports the runtime itself as alive.
    assert_eq!(
        http.get(format!("{}/health", server.base_url))
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::OK
    );
    server.stop().await;
}

#[tokio::test]
async fn provider_model_not_found_maps_to_404() {
    struct NotFoundProvider;
    impl ModelProvider for NotFoundProvider {
        fn name(&self) -> &'static str {
            "stub"
        }
        fn generate<'a>(&'a self, _request: GenerationRequest) -> GenerationFuture<'a> {
            Box::pin(async { Err(ProviderError::ModelNotFound("ghost:7b".into())) })
        }
    }

    let state = Arc::new(RuntimeState::new(
        RuntimeConfig::default(),
        Arc::new(NotFoundProvider),
    ));
    let server = TestServer::start(state).await;
    let response = Client::new()
        .post(format!("{}/v1/chat", server.base_url))
        .json(&json!({"model": "ghost:7b", "message": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body["error"]["code"], "model_not_found");
    server.stop().await;
}
