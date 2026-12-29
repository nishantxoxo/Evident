from app.core.config import Settings


def test_settings_defaults_are_development_safe() -> None:
    settings = Settings(
        cors_origins="http://localhost:3000, https://example.com",
        environment="development",
    )

    assert settings.environment == "development"
    assert settings.cors_origin_list == [
        "http://localhost:3000",
        "https://example.com",
    ]
