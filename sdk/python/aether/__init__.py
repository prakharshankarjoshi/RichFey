"""AETHER Core Python SDK (v0.1.0).

Define an AI with a small Python API and communicate with the local Rust
AETHER runtime over HTTP. Capabilities are descriptive metadata only in v0.1.
"""

from .ai import AI
from .client import AetherClient
from .errors import (
    AetherConnectionError,
    AetherError,
    AetherModelNotFoundError,
    AetherProviderError,
    AetherProviderUnavailableError,
    AetherServerError,
    AetherSessionNotFoundError,
    AetherValidationError,
)
from .types import Behaviour, ChatResponse, Message, Persona, Usage

__version__ = "0.1.0"

__all__ = [
    "AI",
    "AetherClient",
    "AetherConnectionError",
    "AetherError",
    "AetherModelNotFoundError",
    "AetherProviderError",
    "AetherProviderUnavailableError",
    "AetherServerError",
    "AetherSessionNotFoundError",
    "AetherValidationError",
    "Behaviour",
    "ChatResponse",
    "Message",
    "Persona",
    "Usage",
    "__version__",
]
