import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_defaults_are_development_safe() -> None:
    settings = Settings(
        _env_file=None,
        cors_origins="http://localhost:3000, https://example.com",
        environment="development",
    )

    assert settings.environment == "development"
    assert settings.cors_origin_list == [
        "http://localhost:3000",
        "https://example.com",
    ]


def test_gemini_settings_have_expected_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.gemini_api_key == ""
    assert settings.gemini_model_name == "gemini-3.8-flash"
    assert settings.gemini_temperature == 0.0
    assert settings.gemini_max_output_tokens == 1024
    assert settings.gemini_timeout_seconds == 30.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gemini_model_name", ""),
        ("gemini_temperature", -0.1),
        ("gemini_temperature", 2.1),
        ("gemini_max_output_tokens", 0),
        ("gemini_max_output_tokens", 65537),
        ("gemini_timeout_seconds", 0),
        ("gemini_timeout_seconds", 300.1),
    ],
)
def test_gemini_settings_reject_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})
