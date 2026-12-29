//! AETHER Core runtime (v0.1.0).
//!
//! A provider-independent AI runtime that compiles persona configuration into
//! system instructions, assembles bounded conversation context, and delegates
//! generation to a [`provider::ModelProvider`] implementation (Ollama by
//! default). Sessions are in-memory only; there is no persistent memory and
//! capabilities are descriptive metadata rather than executable tools.

pub mod config;
pub mod context;
pub mod engine;
pub mod error;
pub mod models;
pub mod persona;
pub mod provider;
pub mod server;
pub mod state;

pub use config::{ProviderKind, RuntimeConfig};
pub use context::{ContextAssembler, Session, SessionStore};
pub use engine::InferenceEngine;
pub use error::{ApiError, ValidationError};
pub use models::{
    ChatRequest, ChatResponse, DeleteSessionResponse, HealthResponse, SessionResponse, Usage,
};
pub use persona::{Behaviour, Persona, Verbosity};
pub use provider::{
    GenerationFuture, GenerationRequest, GenerationResponse, Message, ModelProvider, ProviderError,
    Role,
};
pub use server::{build_router, serve};
pub use state::RuntimeState;
