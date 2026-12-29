//! HTTP API request and response structures (serde-serialized JSON).

use serde::{Deserialize, Serialize};

use crate::context::{validate_session_id, Session};
use crate::error::ValidationError;
use crate::persona::Persona;
use crate::provider::Message;
use crate::state::RuntimeState;

/// Maximum number of descriptive capability labels accepted per request.
pub const MAX_CAPABILITIES: usize = 32;
/// Maximum length of a single capability label.
pub const MAX_CAPABILITY_LEN: usize = 64;
/// Maximum length of a user message.
pub const MAX_MESSAGE_LEN: usize = 32_000;
/// Maximum length of a model identifier.
pub const MAX_MODEL_LEN: usize = 256;

/// Request body for `POST /v1/chat`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatRequest {
    /// Model identifier to pass to the configured provider.
    pub model: String,
    /// Optional persona configuration compiled into system instructions.
    #[serde(default)]
    pub persona: Option<Persona>,
    /// Descriptive capability labels; metadata only in v0.1, never executed.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Existing conversation session, or `None` to start a new one.
    #[serde(default)]
    pub session_id: Option<String>,
    /// User message for this turn.
    pub message: String,
}

impl ChatRequest {
    /// Validates every user-supplied field before any provider call is made.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.model.trim().is_empty() {
            return Err(ValidationError::new("model", "must not be blank"));
        }
        if self.model.len() > MAX_MODEL_LEN {
            return Err(ValidationError::new(
                "model",
                format!("must be at most {MAX_MODEL_LEN} characters"),
            ));
        }
        if self.message.trim().is_empty() {
            return Err(ValidationError::new("message", "must not be blank"));
        }
        if self.message.len() > MAX_MESSAGE_LEN {
            return Err(ValidationError::new(
                "message",
                format!("must be at most {MAX_MESSAGE_LEN} characters"),
            ));
        }
        if let Some(id) = self.session_id.as_deref() {
            validate_session_id(id)?;
        }
        if let Some(persona) = &self.persona {
            persona.validate()?;
        }
        if self.capabilities.len() > MAX_CAPABILITIES {
            return Err(ValidationError::new(
                "capabilities",
                format!("at most {MAX_CAPABILITIES} capabilities are allowed"),
            ));
        }
        for capability in &self.capabilities {
            if capability.trim().is_empty() {
                return Err(ValidationError::new(
                    "capabilities",
                    "capability labels must not be blank",
                ));
            }
            if capability.len() > MAX_CAPABILITY_LEN {
                return Err(ValidationError::new(
                    "capabilities",
                    format!("capability labels must be at most {MAX_CAPABILITY_LEN} characters"),
                ));
            }
        }
        Ok(())
    }
}

/// Token counts when reported by the provider.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    /// Input token count, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Output token count, if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
}

/// Response body for `POST /v1/chat`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    /// Generated assistant text.
    pub reply: String,
    /// Model that produced the reply.
    pub model: String,
    /// Session identifier used for this turn (existing or newly created).
    pub session_id: String,
    /// Provider that handled the request.
    pub provider: String,
    /// Optional provider-reported token usage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Response body for `GET /health`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    /// Liveness status of the runtime process.
    pub status: String,
    /// Runtime version.
    pub version: String,
    /// Active model provider name.
    pub provider: String,
}

/// Response body for `GET /v1/sessions/{session_id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionResponse {
    /// Session identifier.
    pub session_id: String,
    /// Stored user and assistant messages in chronological order.
    pub messages: Vec<Message>,
}

impl From<&Session> for SessionResponse {
    fn from(session: &Session) -> Self {
        Self {
            session_id: session.id.clone(),
            messages: session.messages.clone(),
        }
    }
}

/// Response body for `DELETE /v1/sessions/{session_id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeleteSessionResponse {
    /// Whether a session was removed.
    pub deleted: bool,
}

/// Convenience constructor used by `/health` to describe the running state.
impl HealthResponse {
    /// Builds a health response from the active runtime state.
    pub fn from_state(state: &RuntimeState) -> Self {
        Self {
            status: "ok".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            provider: state.provider_name().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_request() -> ChatRequest {
        ChatRequest {
            model: "qwen2.5:0.5b".into(),
            persona: None,
            capabilities: vec![],
            session_id: None,
            message: "Explain differentiation.".into(),
        }
    }

    #[test]
    fn accepts_valid_request() {
        assert!(valid_request().validate().is_ok());
    }

    #[test]
    fn rejects_invalid_fields() {
        let mut req = valid_request();
        req.model = " ".into();
        assert_eq!(req.validate().unwrap_err().field, "model");

        req = valid_request();
        req.message = " ".into();
        assert_eq!(req.validate().unwrap_err().field, "message");

        req = valid_request();
        req.capabilities = vec!["".into()];
        assert_eq!(req.validate().unwrap_err().field, "capabilities");

        req = valid_request();
        req.session_id = Some("bad\nid".into());
        assert_eq!(req.validate().unwrap_err().field, "session_id");
    }

    #[test]
    fn chat_response_json_has_expected_shape() {
        let response = ChatResponse {
            reply: "hello".into(),
            model: "m".into(),
            session_id: "s".into(),
            provider: "mock".to_string(),
            usage: None,
        };
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["reply"], "hello");
        assert_eq!(json["provider"], "mock");
        assert!(json.get("usage").is_none());
    }
}
