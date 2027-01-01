from typing import Protocol


class GenerationProviderError(Exception):
    """Base error for text generation providers."""


class ProviderConfigurationError(GenerationProviderError):
    """The provider is missing required configuration."""


class ProviderTimeoutError(GenerationProviderError):
    """The provider request timed out."""


class ProviderRateLimitError(GenerationProviderError):
    """The provider rejected the request due to rate or quota limits."""


class ProviderError(GenerationProviderError):
    """The provider failed to complete a request."""


class GenerationProvider(Protocol):
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...
