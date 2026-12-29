//! Shared application state for the Axum service.

use std::sync::Arc;
use std::time::Duration;

use reqwest::Client;

use crate::config::{ProviderKind, RuntimeConfig};
use crate::context::SessionStore;
use crate::engine::InferenceEngine;
use crate::provider::mock::MockProvider;
use crate::provider::ollama::OllamaProvider;
use crate::provider::ModelProvider;

/// Process-wide runtime state shared across HTTP requests.
pub struct RuntimeState {
    config: RuntimeConfig,
    engine: InferenceEngine,
    sessions: SessionStore,
}

impl RuntimeState {
    /// Builds state around an explicit provider implementation.
    pub fn new(config: RuntimeConfig, provider: Arc<dyn ModelProvider>) -> Self {
        let context_limit = config.context_limit;
        Self {
            config,
            engine: InferenceEngine::new(provider, context_limit),
            sessions: SessionStore::new(context_limit.saturating_sub(2)),
        }
    }

    /// Builds state from configuration, constructing the selected provider.
    ///
    /// This does not perform any network calls; an unavailable Ollama service
    /// is reported when a generation request is made.
    pub fn from_config(config: &RuntimeConfig) -> Self {
        let provider: Arc<dyn ModelProvider> = match config.provider {
            ProviderKind::Ollama => {
                let client = Client::builder()
                    .timeout(Duration::from_secs(config.request_timeout.as_secs().max(1)))
                    .build()
                    .expect("failed to construct HTTP client for Ollama");
                Arc::new(OllamaProvider::new(&config.ollama_url, client))
            }
            ProviderKind::Mock => Arc::new(MockProvider::new()),
        };
        Self::new(config.clone(), provider)
    }

    /// Returns the validated runtime configuration.
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }

    /// Name of the active model provider.
    pub fn provider_name(&self) -> &'static str {
        self.engine.provider_name()
    }

    /// Returns the inference engine.
    pub fn engine(&self) -> &InferenceEngine {
        &self.engine
    }

    /// Returns the in-memory conversation session store.
    pub fn sessions(&self) -> &SessionStore {
        &self.sessions
    }
}
