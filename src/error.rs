//! Structured errors for configuration validation and HTTP API responses.

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

use crate::provider::ProviderError;

/// A field-level validation failure produced while checking user configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    /// Name of the offending configuration field (for example `"model"`).
    pub field: &'static str,
    /// Human-readable explanation of why the value is invalid.
    pub message: String,
}

impl ValidationError {
    /// Creates a validation error for a named field.
    pub fn new(field: &'static str, message: impl Into<String>) -> Self {
        Self {
            field,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for ValidationError {}

/// An error rendered as a JSON envelope by the runtime HTTP API.
///
/// Every error has a stable machine-readable `code`, an HTTP `status`, a
/// human-readable `message`, and optional structured `details`.
#[derive(Debug, Clone)]
pub struct ApiError {
    /// HTTP status code for the response.
    pub status: StatusCode,
    /// Stable error code (for example `"validation_error"`).
    pub code: &'static str,
    /// Human-readable description of the failure.
    pub message: String,
    /// Optional structured diagnostic data.
    pub details: Option<Value>,
}

impl ApiError {
    /// Creates a 400 validation error with field details.
    pub fn validation(error: ValidationError) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "validation_error",
            message: error.message,
            details: Some(json!({ "field": error.field })),
        }
    }

    /// Creates a 404 error for an unknown session.
    pub fn session_not_found(session_id: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: "session_not_found",
            message: format!("session '{session_id}' does not exist"),
            details: Some(json!({ "session_id": session_id })),
        }
    }

    /// Creates a 404 error for an unknown model.
    pub fn model_not_found(model: &str) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code: "model_not_found",
            message: format!("model '{model}' was not found by the provider"),
            details: Some(json!({ "model": model })),
        }
    }

    /// Creates a 503 error when the model provider cannot be reached.
    pub fn provider_unavailable(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "provider_unavailable",
            message: message.into(),
            details: None,
        }
    }

    /// Creates a 502 error when the provider returns a failure or malformed data.
    pub fn provider_error(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            code: "provider_error",
            message: message.into(),
            details: None,
        }
    }

    /// Creates a 500 error for an unexpected runtime failure.
    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "internal_error",
            message: message.into(),
            details: None,
        }
    }
}

impl From<ValidationError> for ApiError {
    fn from(error: ValidationError) -> Self {
        Self::validation(error)
    }
}

impl From<ProviderError> for ApiError {
    fn from(error: ProviderError) -> Self {
        match error {
            ProviderError::Unavailable(message) => Self::provider_unavailable(message),
            ProviderError::ModelNotFound(model) => Self::model_not_found(&model),
            ProviderError::RequestFailed(message) => Self::provider_error(message),
            ProviderError::InvalidResponse(message) => Self::provider_error(message),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_error_maps_to_400_with_field() {
        let err = ApiError::from(ValidationError::new("model", "must not be empty"));
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.code, "validation_error");
        assert_eq!(err.details, Some(json!({ "field": "model" })));
    }

    #[test]
    fn provider_errors_map_to_expected_statuses() {
        assert_eq!(
            ApiError::from(ProviderError::Unavailable("down".into())).status,
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            ApiError::from(ProviderError::ModelNotFound("m".into())).code,
            "model_not_found"
        );
        assert_eq!(
            ApiError::from(ProviderError::RequestFailed("bad".into())).status,
            StatusCode::BAD_GATEWAY
        );
    }
}
