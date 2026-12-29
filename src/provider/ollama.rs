//! Ollama HTTP provider backed by `reqwest`.
//!
//! Uses Ollama's `/api/chat` endpoint with streaming disabled. Ollama is not
//! contacted at startup; unavailability is surfaced gracefully on generation.

use reqwest::Client;
use serde::{Deserialize, Serialize};

use super::{
    GenerationFuture, GenerationRequest, GenerationResponse, Message, ModelProvider, ProviderError,
};

/// Default base URL for the Ollama HTTP API.
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:11434";

/// Implementation of [`ModelProvider`] for an Ollama server.
pub struct OllamaProvider {
    base_url: String,
    client: Client,
}

#[derive(Serialize)]
struct OllamaChatRequest<'a> {
    model: &'a str,
    messages: &'a [Message],
    stream: bool,
}

#[derive(Deserialize)]
struct OllamaChatResponse {
    message: OllamaMessage,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
    #[serde(default)]
    eval_count: Option<u64>,
}

#[derive(Deserialize)]
struct OllamaMessage {
    content: String,
}

impl OllamaProvider {
    /// Creates a provider targeting `base_url` with an already-configured HTTP client.
    pub fn new(base_url: impl Into<String>, client: Client) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_string();
        Self { base_url, client }
    }

    /// Returns the Ollama base URL configured for this provider.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }
}

impl ModelProvider for OllamaProvider {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn generate<'a>(&'a self, request: GenerationRequest) -> GenerationFuture<'a> {
        Box::pin(async move {
            if request.model.trim().is_empty() {
                return Err(ProviderError::InvalidResponse(
                    "model identifier must not be empty".to_string(),
                ));
            }

            let url = format!("{}/api/chat", self.base_url);
            let body = OllamaChatRequest {
                model: &request.model,
                messages: &request.messages,
                stream: false,
            };

            let response = self
                .client
                .post(url)
                .json(&body)
                .send()
                .await
                .map_err(|err| {
                    ProviderError::Unavailable(format!(
                        "cannot communicate with Ollama at {}: {err}",
                        self.base_url
                    ))
                })?;

            let status = response.status();
            if !status.is_success() {
                let body = response.text().await.unwrap_or_default();
                let summary = if body.len() > 300 {
                    format!("{}…", &body[..300])
                } else {
                    body
                };
                if status == reqwest::StatusCode::NOT_FOUND
                    && summary.to_lowercase().contains("model")
                {
                    return Err(ProviderError::ModelNotFound(request.model));
                }
                return Err(ProviderError::RequestFailed(format!(
                    "Ollama returned HTTP {status}: {summary}"
                )));
            }

            let parsed: OllamaChatResponse = response.json().await.map_err(|err| {
                ProviderError::InvalidResponse(format!("failed to decode Ollama response: {err}"))
            })?;

            Ok(GenerationResponse {
                content: parsed.message.content,
                prompt_tokens: parsed.prompt_eval_count,
                completion_tokens: parsed.eval_count,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use tokio::net::TcpListener;

    async fn start_fake_ollama(
        handler: impl Fn(serde_json::Value) -> (axum::http::StatusCode, String)
            + Clone
            + Send
            + Sync
            + 'static,
    ) -> String {
        let app = Router::new().route(
            "/api/chat",
            post(move |Json(payload): Json<serde_json::Value>| {
                let handler = handler.clone();
                async move {
                    let (status, body) = handler(payload);
                    (status, body)
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    fn client() -> Client {
        Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn sends_expected_payload_and_parses_response() {
        let url = start_fake_ollama(|payload| {
            assert_eq!(payload["model"], "test-model");
            assert_eq!(payload["stream"], false);
            assert_eq!(payload["messages"][0]["role"], "system");
            assert_eq!(payload["messages"][0]["content"], "be helpful");
            assert_eq!(payload["messages"][1]["content"], "hello");
            (
                axum::http::StatusCode::OK,
                r#"{"message":{"role":"assistant","content":"hi there"},"prompt_eval_count":7,"eval_count":2}"#
                    .to_string(),
            )
        })
        .await;

        let provider = OllamaProvider::new(url, client());
        let reply = provider
            .generate(GenerationRequest {
                model: "test-model".into(),
                messages: vec![Message::system("be helpful"), Message::user("hello")],
            })
            .await
            .unwrap();
        assert_eq!(reply.content, "hi there");
        assert_eq!(reply.prompt_tokens, Some(7));
        assert_eq!(reply.completion_tokens, Some(2));
    }

    #[tokio::test]
    async fn maps_model_not_found() {
        let url = start_fake_ollama(|_| {
            (
                axum::http::StatusCode::NOT_FOUND,
                r#"{"error":"model 'ghost' not found"}"#.to_string(),
            )
        })
        .await;
        let provider = OllamaProvider::new(url, client());
        let err = provider
            .generate(GenerationRequest {
                model: "ghost".into(),
                messages: vec![Message::user("hi")],
            })
            .await
            .unwrap_err();
        assert_eq!(err, ProviderError::ModelNotFound("ghost".into()));
    }

    #[tokio::test]
    async fn maps_server_error() {
        let url = start_fake_ollama(|_| {
            (
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "internal failure".to_string(),
            )
        })
        .await;
        let provider = OllamaProvider::new(url, client());
        let err = provider
            .generate(GenerationRequest {
                model: "test-model".into(),
                messages: vec![Message::user("hi")],
            })
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::RequestFailed(_)));
    }

    #[tokio::test]
    async fn handles_unreachable_ollama_gracefully() {
        // Bind and immediately drop a listener to obtain a nearly-certainly closed port.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let provider = OllamaProvider::new(format!("http://127.0.0.1:{port}"), client());
        let err = provider
            .generate(GenerationRequest {
                model: "test-model".into(),
                messages: vec![Message::user("hi")],
            })
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::Unavailable(_)));
    }

    #[tokio::test]
    async fn handles_malformed_json() {
        let url = start_fake_ollama(|_| (axum::http::StatusCode::OK, "not json".to_string())).await;
        let provider = OllamaProvider::new(url, client());
        let err = provider
            .generate(GenerationRequest {
                model: "test-model".into(),
                messages: vec![Message::user("hi")],
            })
            .await
            .unwrap_err();
        assert!(matches!(err, ProviderError::InvalidResponse(_)));
    }
}
