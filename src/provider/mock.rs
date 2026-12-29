//! Deterministic stub provider for tests and offline development.
//!
//! This is **not** an AI model, memory system, or neural network. It echoes the
//! model name and latest user message so infrastructure can be verified without
//! a running Ollama server.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::{GenerationFuture, GenerationRequest, GenerationResponse, ModelProvider};

/// A deterministic provider used by automated tests and `--provider mock`.
pub struct MockProvider {
    calls: AtomicUsize,
}

impl MockProvider {
    /// Creates a new mock provider with a zeroed call counter.
    pub fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    /// Number of generation calls handled so far.
    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl Default for MockProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelProvider for MockProvider {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn generate<'a>(&'a self, request: GenerationRequest) -> GenerationFuture<'a> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let last_user = request
                .messages
                .iter()
                .rev()
                .find(|m| m.role == super::Role::User)
                .map(|m| m.content.as_str())
                .unwrap_or("");
            Ok(GenerationResponse {
                content: format!("[mock:{}] {last_user}", request.model),
                prompt_tokens: None,
                completion_tokens: None,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::Message;

    #[tokio::test]
    async fn echoes_model_and_latest_user_message() {
        let provider = MockProvider::new();
        let result = provider
            .generate(GenerationRequest {
                model: "stub-model".into(),
                messages: vec![
                    Message::system("system"),
                    Message::user("first"),
                    Message::assistant("reply"),
                    Message::user("second"),
                ],
            })
            .await
            .unwrap();
        assert_eq!(result.content, "[mock:stub-model] second");
        assert_eq!(provider.calls(), 1);
    }
}
