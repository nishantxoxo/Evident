from collections.abc import Mapping
from typing import Any, NoReturn

import httpx
from google.genai.errors import APIError
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleGenerativeAIError
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.services.generation.provider import (
    ProviderConfigurationError,
    ProviderError,
    ProviderOutputError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    StructuredGenerationResult,
)


class GeminiProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: ChatGoogleGenerativeAI | None = None

    def _get_model(self) -> ChatGoogleGenerativeAI:
        if self._model is None:
            api_key = self.settings.gemini_api_key.strip()
            if not api_key:
                raise ProviderConfigurationError(
                    "Gemini API key is not configured"
                )
            self._model = ChatGoogleGenerativeAI(
                model=self.settings.gemini_model_name,
                temperature=self.settings.gemini_temperature,
                max_tokens=self.settings.gemini_max_output_tokens,
                request_timeout=self.settings.gemini_timeout_seconds,
                api_key=api_key,
            )
        return self._model

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = self._format_messages(system_prompt, user_prompt)
        try:
            response = await self._get_model().ainvoke(messages)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderTimeoutError("Gemini request timed out") from exc
        except (APIError, GoogleGenerativeAIError, httpx.RequestError) as exc:
            self._raise_provider_error(exc)

        return self._response_text(response)

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> BaseModel:
        result = await self._generate_structured(
            system_prompt,
            user_prompt,
            output_schema,
            include_raw=False,
        )
        return result.output

    async def generate_structured_with_metadata(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
    ) -> StructuredGenerationResult:
        return await self._generate_structured(
            system_prompt,
            user_prompt,
            output_schema,
            include_raw=True,
        )

    async def _generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        output_schema: type[BaseModel],
        *,
        include_raw: bool,
    ) -> StructuredGenerationResult:
        messages = self._format_messages(system_prompt, user_prompt)
        try:
            if include_raw:
                structured_model = self._get_model().with_structured_output(
                    output_schema,
                    method="json_schema",
                    include_raw=True,
                )
            else:
                structured_model = self._get_model().with_structured_output(
                    output_schema,
                    method="json_schema",
                )
            response = await structured_model.ainvoke(messages)
            if include_raw:
                if not isinstance(response, dict):
                    raise ProviderOutputError(
                        "Gemini returned output that does not match the requested schema"
                    )
                if response.get("parsing_error") is not None:
                    raise ProviderOutputError(
                        "Gemini returned output that does not match the requested schema"
                    )
                raw_response = response.get("raw")
                parsed_response = response.get("parsed")
                input_tokens, output_tokens = self._token_usage(raw_response)
            else:
                parsed_response = response
                input_tokens = None
                output_tokens = None
            validated_output = output_schema.model_validate(parsed_response)
            return StructuredGenerationResult(
                output=validated_output,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderTimeoutError("Gemini request timed out") from exc
        except (APIError, GoogleGenerativeAIError, httpx.RequestError) as exc:
            self._raise_provider_error(exc)
        except (OutputParserException, ValidationError, TypeError, ValueError) as exc:
            raise ProviderOutputError(
                "Gemini returned output that does not match the requested schema"
            ) from exc

    @staticmethod
    def _token_usage(raw_response: object) -> tuple[int | None, int | None]:
        usage = getattr(raw_response, "usage_metadata", None)
        if not isinstance(usage, Mapping):
            return None, None
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        return (
            input_tokens
            if isinstance(input_tokens, int)
            and not isinstance(input_tokens, bool)
            and input_tokens >= 0
            else None,
            output_tokens
            if isinstance(output_tokens, int)
            and not isinstance(output_tokens, bool)
            and output_tokens >= 0
            else None,
        )

    @staticmethod
    def _format_messages(system_prompt: str, user_prompt: str) -> list[Any]:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_prompt}"),
                ("human", "{user_prompt}"),
            ]
        )
        messages = prompt.format_messages(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return messages

    @classmethod
    def _raise_provider_error(cls, exc: Exception) -> NoReturn:
        api_error = cls._find_api_error(exc)
        if api_error is not None and api_error.code == 429:
            raise ProviderRateLimitError(
                "Gemini rate or quota limit was exceeded"
            ) from exc
        if api_error is not None and api_error.code in (408, 504):
            raise ProviderTimeoutError("Gemini request timed out") from exc
        raise ProviderError("Gemini provider request failed") from exc

    @staticmethod
    def _find_api_error(exc: BaseException) -> APIError | None:
        current: BaseException | None = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, APIError):
                return current
            current = current.__cause__ or current.__context__
        return None

    @staticmethod
    def _response_text(response: Any) -> str:
        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts = []
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict) and isinstance(block.get("text"), str):
                    text_parts.append(block["text"])
            if text_parts:
                return "".join(text_parts)
        raise ProviderError("Gemini returned no textual response")
