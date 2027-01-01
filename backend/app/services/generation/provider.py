from pydantic import BaseModel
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


class ProviderOutputError(ProviderError):
    """The provider returned output that does not match the requested schema."""


class GenerationProvider(Protocol):
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class StructuredGenerationProvider(GenerationProvider, Protocol):
    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> BaseModel:
        ...
