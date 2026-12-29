"""Low-level HTTP client for the AETHER runtime."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from .errors import (
    AetherError,
    AetherConnectionError,
    AetherModelNotFoundError,
    AetherProviderError,
    AetherProviderUnavailableError,
    AetherServerError,
    AetherSessionNotFoundError,
    AetherValidationError,
)
from .types import ChatResponse, parse_chat_response, parse_messages

DEFAULT_RUNTIME_URL = "http://127.0.0.1:8080"
DEFAULT_TIMEOUT = 120.0

_ERROR_BY_CODE = {
    "validation_error": AetherValidationError,
    "model_not_found": AetherModelNotFoundError,
    "session_not_found": AetherSessionNotFoundError,
    "provider_unavailable": AetherProviderUnavailableError,
    "provider_error": AetherProviderError,
    "internal_error": AetherServerError,
    "not_found": AetherServerError,
}


class AetherClient:
    """Synchronous HTTP client for the local AETHER runtime service.

    Args:
        base_url: Base URL of the runtime (default ``http://127.0.0.1:8080``).
        timeout: Per-request timeout in seconds.
        transport: Optional ``httpx.BaseTransport`` (useful for unit tests).
    """

    def __init__(
        self,
        base_url: str = DEFAULT_RUNTIME_URL,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if not base_url.strip():
            raise AetherValidationError("base_url must not be blank")
        if timeout <= 0:
            raise AetherValidationError("timeout must be greater than zero")
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url, timeout=timeout, transport=transport
        )

    def health(self) -> Dict[str, Any]:
        """Returns the runtime's liveness status."""
        return self._request("GET", "/health")

    def chat(self, payload: Dict[str, Any]) -> ChatResponse:
        """Sends one chat turn and returns the parsed response."""
        data = self._request("POST", "/v1/chat", json=payload)
        return parse_chat_response(data)

    def session_history(self, session_id: str) -> List[Any]:
        """Returns stored messages for a session, or ``[]`` if absent."""
        try:
            data = self._request("GET", f"/v1/sessions/{session_id}")
        except AetherSessionNotFoundError:
            return []
        return parse_messages(data["messages"])

    def delete_session(self, session_id: str) -> bool:
        """Deletes a session and returns whether it existed."""
        data = self._request("DELETE", f"/v1/sessions/{session_id}")
        return bool(data["deleted"])

    def _request(self, method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except (httpx.TransportError,) as exc:
            raise AetherConnectionError(
                f"cannot reach AETHER runtime at {self.base_url}: {exc}"
            ) from exc

        if response.is_success:
            return response.json()

        code: Optional[str] = None
        message = response.text
        try:
            error = response.json().get("error", {})
            code = error.get("code")
            message = error.get("message", message)
            details = error.get("details")
            if isinstance(details, dict) and details.get("field"):
                message = f"{details['field']}: {message}"
        except ValueError:
            pass

        exc_type = _ERROR_BY_CODE.get(code or "") or self._error_for_status(
            response.status_code
        )
        raise exc_type(f"AETHER runtime error ({code or response.status_code}): {message}")

    @staticmethod
    def _error_for_status(status_code: int) -> type[AetherError]:
        if status_code == 400:
            return AetherValidationError
        if status_code == 404:
            return AetherSessionNotFoundError
        if status_code == 503:
            return AetherProviderUnavailableError
        if status_code == 502:
            return AetherProviderError
        return AetherServerError

    def close(self) -> None:
        """Closes the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> "AetherClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
