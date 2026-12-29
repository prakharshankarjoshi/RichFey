//! Inference orchestration: validation, persona compilation, context assembly,
//! provider invocation and session updates.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::context::{ContextAssembler, SessionStore};
use crate::error::ApiError;
use crate::models::{ChatRequest, ChatResponse, Usage};
use crate::provider::{GenerationRequest, ModelProvider};

/// Orchestrates a single chat turn from request to response.
pub struct InferenceEngine {
    provider: Arc<dyn ModelProvider>,
    context: ContextAssembler,
}

impl InferenceEngine {
    /// Creates an engine using `provider` and a maximum context size of `context_limit` messages.
    pub fn new(provider: Arc<dyn ModelProvider>, context_limit: usize) -> Self {
        Self {
            provider,
            context: ContextAssembler::new(context_limit),
        }
    }

    /// Name of the configured model provider.
    pub fn provider_name(&self) -> &'static str {
        self.provider.name()
    }

    /// Configured context limit (messages per provider request).
    pub fn context_limit(&self) -> usize {
        self.context.limit()
    }

    /// Executes one chat turn and updates the session history on success.
    pub async fn chat(
        &self,
        sessions: &SessionStore,
        request: ChatRequest,
    ) -> Result<ChatResponse, ApiError> {
        request.validate()?;

        let persona = request.persona.unwrap_or_default();
        let system = persona.compile();
        let session_id = request.session_id.unwrap_or_else(new_session_id);

        // Do not hold the session lock while awaiting the model provider.
        let history = sessions.history(&session_id).await.unwrap_or_default();
        let messages = self.context.assemble(&system, &history, &request.message);

        let generated = self
            .provider
            .generate(GenerationRequest {
                model: request.model.clone(),
                messages,
            })
            .await?;

        sessions
            .append_turn(&session_id, request.message, generated.content.clone())
            .await;

        Ok(ChatResponse {
            reply: generated.content,
            model: request.model,
            session_id,
            provider: self.provider.name().to_string(),
            usage: (generated.prompt_tokens.is_some() || generated.completion_tokens.is_some())
                .then_some(Usage {
                    prompt_tokens: generated.prompt_tokens,
                    completion_tokens: generated.completion_tokens,
                }),
        })
    }
}

fn new_session_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sess-{:x}-{:x}-{:x}", std::process::id(), nanos, seq)
}
