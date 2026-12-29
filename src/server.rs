//! Axum HTTP server and route handlers.

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;
use tokio::net::TcpListener;

use crate::config::RuntimeConfig;
use crate::context::validate_session_id;
use crate::error::{ApiError, ValidationError};
use crate::models::{
    ChatRequest, ChatResponse, DeleteSessionResponse, HealthResponse, SessionResponse,
};
use crate::state::RuntimeState;

/// Builds the Axum router for the AETHER HTTP API.
pub fn build_router(state: Arc<RuntimeState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/chat", post(chat))
        .route(
            "/v1/sessions/{session_id}",
            get(get_session).delete(delete_session),
        )
        .fallback(not_found)
        .with_state(state)
}

/// Binds the configured interface and serves requests until `shutdown` resolves.
pub async fn serve(
    config: RuntimeConfig,
    state: Arc<RuntimeState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let addr: SocketAddr = format!("{}:{}", config.host, config.port)
        .parse()
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(
        address = %listener.local_addr()?,
        provider = state.provider_name(),
        context_limit = config.context_limit,
        "AETHER runtime listening"
    );
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown)
        .await
}

async fn health(State(state): State<Arc<RuntimeState>>) -> Json<HealthResponse> {
    Json(HealthResponse::from_state(&state))
}

async fn chat(
    State(state): State<Arc<RuntimeState>>,
    payload: Result<Json<ChatRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<ChatResponse>, ApiError> {
    let Json(request) = payload.map_err(|rejection| {
        ApiError::validation(ValidationError::new("body", rejection.body_text()))
    })?;
    let response = state.engine().chat(state.sessions(), request).await?;
    Ok(Json(response))
}

async fn get_session(
    State(state): State<Arc<RuntimeState>>,
    Path(session_id): Path<String>,
) -> Result<impl IntoResponse, ApiError> {
    validate_session_id(&session_id)?;
    let history = state
        .sessions()
        .history(&session_id)
        .await
        .ok_or_else(|| ApiError::session_not_found(&session_id))?;
    Ok((
        StatusCode::OK,
        Json(SessionResponse {
            session_id,
            messages: history,
        }),
    ))
}

async fn delete_session(
    State(state): State<Arc<RuntimeState>>,
    Path(session_id): Path<String>,
) -> Result<Json<DeleteSessionResponse>, ApiError> {
    validate_session_id(&session_id)?;
    let deleted = state.sessions().delete(&session_id).await;
    Ok(Json(DeleteSessionResponse { deleted }))
}

/// Fallback handler for unknown routes, returning the standard error envelope.
pub async fn not_found() -> impl IntoResponse {
    ApiError {
        status: StatusCode::NOT_FOUND,
        code: "not_found",
        message: "route does not exist".to_string(),
        details: Some(json!({})),
    }
}
