//! Model-provider abstraction and concrete provider implementations.
//!
//! Persona compilation and context assembly produce provider-neutral
//! [`Message`] values. Providers translate a [`GenerationRequest`] into their
//! own wire format and return a [`GenerationResponse`].

pub mod mock;
pub mod ollama;

use std::future::Future;
use std::pin::Pin;

use serde::{Deserialize, Serialize};

/// Role of a single chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Compiled persona/system instructions.
    System,
    /// Input from the user.
    User,
    /// Output from the assistant.
    Assistant,
}

/// A single provider-neutral chat message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// Author role of the message.
    pub role: Role,
    /// Text content of the message.
    pub content: String,
}

impl Message {
    /// Creates a message with the given role and text content.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// Creates a system instruction message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    /// Creates a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    /// Creates an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// Provider-independent generation request.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Model identifier as supplied by the caller (never hardcoded in the runtime).
    pub model: String,
    /// Ordered messages forming the prompt (system + conversation history + user).
    pub messages: Vec<Message>,
}

/// Provider-independent generation result.
#[derive(Debug, Clone)]
pub struct GenerationResponse {
    /// Generated assistant text.
    pub content: String,
    /// Number of input tokens, if the provider reports it.
    pub prompt_tokens: Option<u64>,
    /// Number of output tokens, if the provider reports it.
    pub completion_tokens: Option<u64>,
}

/// Failures produced by a model provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    /// The provider service is unreachable or timed out.
    Unavailable(String),
    /// The requested model does not exist at the provider.
    ModelNotFound(String),
    /// The provider returned an error status.
    RequestFailed(String),
    /// The provider returned data that could not be interpreted.
    InvalidResponse(String),
}

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProviderError::Unavailable(msg) => write!(f, "provider unavailable: {msg}"),
            ProviderError::ModelNotFound(model) => write!(f, "model not found: {model}"),
            ProviderError::RequestFailed(msg) => write!(f, "provider request failed: {msg}"),
            ProviderError::InvalidResponse(msg) => write!(f, "invalid provider response: {msg}"),
        }
    }
}

impl std::error::Error for ProviderError {}

/// Boxed future returned by [`ModelProvider::generate`].
///
/// Using an explicit boxed future keeps the trait object-safe without adding
/// an external `async_trait` dependency.
pub type GenerationFuture<'a> =
    Pin<Box<dyn Future<Output = Result<GenerationResponse, ProviderError>> + Send + 'a>>;

/// Interface implemented by every model provider in AETHER.
pub trait ModelProvider: Send + Sync {
    /// Stable provider name (reported by the health endpoint).
    fn name(&self) -> &'static str;

    /// Generates one assistant response for the supplied prompt.
    fn generate<'a>(&'a self, request: GenerationRequest) -> GenerationFuture<'a>;
}
