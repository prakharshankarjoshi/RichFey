"""High-level Python developer API for defining an AI."""

from __future__ import annotations

import os
import secrets
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import httpx

from .client import AetherClient, DEFAULT_RUNTIME_URL, DEFAULT_TIMEOUT
from .errors import AetherValidationError
from .types import Behaviour, ChatResponse, Message, Persona

MAX_NAME_LEN = 128
MAX_ROLE_LEN = 256
MAX_MODEL_LEN = 256
MAX_INSTRUCTIONS_LEN = 8_000
MAX_CAPABILITIES = 32
MAX_CAPABILITY_LEN = 64


class AI:
    """Defines an AI backed by the local AETHER runtime.

    ``capabilities`` are descriptive metadata in v0.1; they are not executable
    tools and no functions are registered or invoked. Conversation history is
    maintained in a runtime session for the lifetime of the runtime process;
    there is no persistent memory.

    Example:
        >>> tutor = AI(name="MathTutor", model="qwen2.5:3b",
        ...            persona="You are a mathematics tutor.",
        ...            capabilities=["explain", "calculate"])
        >>> response = tutor.chat("Explain differentiation.")
        >>> print(response)
    """

    def __init__(
        self,
        name: str,
        model: str,
        persona: Union[str, Persona, None] = None,
        *,
        role: Optional[str] = None,
        behaviour: Union[Behaviour, Dict[str, Any], None] = None,
        capabilities: Optional[Iterable[str]] = None,
        runtime_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.name = _validate_text("name", name, MAX_NAME_LEN, required=True)
        self.model = _validate_text("model", model, MAX_MODEL_LEN, required=True)
        self.role = _validate_text("role", role, MAX_ROLE_LEN, required=False)
        self.capabilities = _validate_capabilities(capabilities or [])
        self.behaviour = _coerce_behaviour(behaviour)
        self.persona = _coerce_persona(persona, self.name, self.role, self.behaviour)

        url = runtime_url or os.environ.get("AETHER_RUNTIME_URL", DEFAULT_RUNTIME_URL)
        self._client = AetherClient(base_url=url, timeout=timeout, transport=transport)
        self._session_id: Optional[str] = None

    @property
    def session_id(self) -> Optional[str]:
        """Active conversation session ID, or ``None`` before the first chat."""
        return self._session_id

    def chat(self, message: str, *, session_id: Optional[str] = None) -> ChatResponse:
        """Sends a user message and returns the assistant's reply.

        When ``session_id`` is omitted, the AI's active session is reused so
        conversation history accumulates across calls.
        """
        text = _validate_text("message", message, 32_000, required=True)
        target_session = session_id or self._session_id or _new_session_id()
        payload: Dict[str, Any] = {
            "model": self.model,
            "persona": self.persona.to_dict(),
            "capabilities": list(self.capabilities),
            "session_id": target_session,
            "message": text,
        }
        response = self._client.chat(payload)
        if session_id is None:
            self._session_id = response.session_id
        return response

    def new_session(self) -> str:
        """Starts a fresh conversation session and makes it active."""
        self._session_id = _new_session_id()
        return self._session_id

    def history(self, session_id: Optional[str] = None) -> List[Message]:
        """Returns stored messages for the given or active session."""
        target = session_id or self._session_id
        if not target:
            return []
        return self._client.session_history(target)

    def reset(self, session_id: Optional[str] = None) -> None:
        """Deletes the given or active session from the runtime."""
        target = session_id or self._session_id
        if target:
            self._client.delete_session(target)
        if session_id is None or session_id == self._session_id:
            self._session_id = None

    def close(self) -> None:
        """Closes the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "AI":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _new_session_id() -> str:
    return f"sess-{secrets.token_hex(8)}"


def _validate_text(
    field: str, value: Optional[str], max_len: int, *, required: bool
) -> Optional[str]:
    if value is None:
        if required:
            raise AetherValidationError(f"{field} must not be empty")
        return None
    if not isinstance(value, str):
        raise AetherValidationError(f"{field} must be a string")
    if required and not value.strip():
        raise AetherValidationError(f"{field} must not be blank")
    if value.strip() and len(value) > max_len:
        raise AetherValidationError(f"{field} must be at most {max_len} characters")
    return value


def _validate_capabilities(values: Iterable[str]) -> Sequence[str]:
    capabilities = list(values)
    if len(capabilities) > MAX_CAPABILITIES:
        raise AetherValidationError(
            f"capabilities must contain at most {MAX_CAPABILITIES} items"
        )
    for item in capabilities:
        if not isinstance(item, str) or not item.strip():
            raise AetherValidationError("capabilities must be non-empty strings")
        if len(item) > MAX_CAPABILITY_LEN:
            raise AetherValidationError(
                f"capability labels must be at most {MAX_CAPABILITY_LEN} characters"
            )
    return capabilities


def _coerce_behaviour(
    value: Union[Behaviour, Dict[str, Any], None],
) -> Optional[Behaviour]:
    if value is None or isinstance(value, Behaviour):
        result = value
    elif isinstance(value, dict):
        result = Behaviour(**value)
    else:
        raise AetherValidationError("behaviour must be a Behaviour or dict")
    if result is not None:
        _validate_text("behaviour.tone", result.tone, 64, required=False)
        _validate_text("behaviour.formality", result.formality, 64, required=False)
        if result.verbosity is not None and result.verbosity not in (
            "concise",
            "balanced",
            "detailed",
        ):
            raise AetherValidationError(
                "behaviour.verbosity must be 'concise', 'balanced' or 'detailed'"
            )
        if len(result.constraints) > 16:
            raise AetherValidationError("behaviour.constraints allows at most 16 items")
        for constraint in result.constraints:
            _validate_text("behaviour.constraints", constraint, 500, required=True)
    return result


def _coerce_persona(
    value: Union[str, Persona, None],
    name: str,
    role: Optional[str],
    behaviour: Optional[Behaviour],
) -> Persona:
    if value is None:
        return Persona(name=name, role=role, behaviour=behaviour)
    if isinstance(value, str):
        _validate_text("persona", value, MAX_INSTRUCTIONS_LEN, required=False)
        return Persona(name=name, role=role, instructions=value, behaviour=behaviour)
    if isinstance(value, Persona):
        _validate_text("persona.name", value.name, MAX_NAME_LEN, required=False)
        _validate_text("persona.role", value.role, MAX_ROLE_LEN, required=False)
        _validate_text(
            "persona.instructions", value.instructions, MAX_INSTRUCTIONS_LEN, required=False
        )
        _coerce_behaviour(value.behaviour)
        merged_behaviour = value.behaviour or behaviour
        return Persona(
            name=value.name or name,
            role=value.role or role,
            instructions=value.instructions,
            behaviour=merged_behaviour,
        )
    raise AetherValidationError("persona must be a string or Persona instance")
