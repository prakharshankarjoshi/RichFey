"""Typed exceptions raised by the AETHER Python SDK."""


class AetherError(Exception):
    """Base class for all AETHER SDK errors."""


class AetherConnectionError(AetherError):
    """The local AETHER runtime could not be reached."""


class AetherValidationError(AetherError):
    """A configuration field or chat message failed validation."""


class AetherProviderError(AetherError):
    """The runtime's model provider failed to generate a response."""


class AetherProviderUnavailableError(AetherProviderError):
    """The model provider (for example Ollama) is unreachable or timed out."""


class AetherModelNotFoundError(AetherError):
    """The requested model does not exist at the provider."""


class AetherSessionNotFoundError(AetherError):
    """The requested conversation session does not exist."""


class AetherServerError(AetherError):
    """The runtime returned an unexpected error."""
