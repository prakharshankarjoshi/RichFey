"""Public data types for persona configuration and chat responses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

VALID_VERBOSITY = frozenset({"concise", "balanced", "detailed"})


@dataclass(frozen=True)
class Behaviour:
    """Optional behavioural configuration for an AI persona.

    Attributes:
        tone: Desired conversational tone (for example ``"patient"``).
        verbosity: One of ``"concise"``, ``"balanced"`` or ``"detailed"``.
        formality: Desired level of formality (for example ``"friendly"``).
        constraints: Plain-language behavioural constraints (not executable tools).
    """

    tone: Optional[str] = None
    verbosity: Optional[str] = None
    formality: Optional[str] = None
    constraints: Sequence[str] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        """Serialises configured fields, omitting unset values."""
        data: Dict[str, Any] = {}
        if self.tone is not None:
            data["tone"] = self.tone
        if self.verbosity is not None:
            data["verbosity"] = self.verbosity
        if self.formality is not None:
            data["formality"] = self.formality
        if self.constraints:
            data["constraints"] = list(self.constraints)
        return data


@dataclass(frozen=True)
class Persona:
    """Provider-independent persona definition.

    Attributes:
        name: Display name of the AI.
        role: Functional role (for example ``"educator"``).
        instructions: Free-form persona instructions.
        behaviour: Optional behavioural settings.
    """

    name: Optional[str] = None
    role: Optional[str] = None
    instructions: Optional[str] = None
    behaviour: Optional[Behaviour] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialises configured fields, omitting unset values."""
        data: Dict[str, Any] = {}
        if self.name is not None:
            data["name"] = self.name
        if self.role is not None:
            data["role"] = self.role
        if self.instructions is not None:
            data["instructions"] = self.instructions
        if self.behaviour is not None:
            data["behaviour"] = self.behaviour.to_dict()
        return data


@dataclass(frozen=True)
class Usage:
    """Token counts reported by the model provider, when available."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


@dataclass(frozen=True)
class ChatResponse:
    """Result of one ``AI.chat`` call.

    ``str(response)`` returns the assistant reply text directly.
    """

    reply: str
    model: str
    session_id: str
    provider: str
    usage: Optional[Usage] = None

    def __str__(self) -> str:
        return self.reply


@dataclass(frozen=True)
class Message:
    """A stored conversation message returned by ``AI.history``."""

    role: str
    content: str


def parse_chat_response(data: Dict[str, Any]) -> ChatResponse:
    """Converts an AETHER HTTP JSON response into a ``ChatResponse``."""
    usage_data = data.get("usage")
    usage = (
        Usage(
            prompt_tokens=usage_data.get("prompt_tokens"),
            completion_tokens=usage_data.get("completion_tokens"),
        )
        if isinstance(usage_data, dict)
        else None
    )
    return ChatResponse(
        reply=data["reply"],
        model=data["model"],
        session_id=data["session_id"],
        provider=data.get("provider", ""),
        usage=usage,
    )


def parse_messages(data: List[Dict[str, Any]]) -> List[Message]:
    """Converts session history JSON into ``Message`` objects."""
    return [Message(role=item["role"], content=item["content"]) for item in data]
