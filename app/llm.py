from langchain_deepseek import ChatDeepSeek

from app.config import Settings


class ConfigurationError(RuntimeError):
    """Raised when the application cannot create the configured model."""


def build_chat_model(settings: Settings) -> ChatDeepSeek:
    if not settings.deepseek_configured:
        raise ConfigurationError(
            "DEEPSEEK_API_KEY is not configured. Add it to the project .env file."
        )

    assert settings.deepseek_api_key is not None
    return ChatDeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        api_base=settings.deepseek_api_base,
        temperature=settings.deepseek_temperature,
        max_retries=settings.deepseek_max_retries,
        timeout=settings.deepseek_timeout_seconds,
        extra_body={"thinking": {"type": "disabled"}},
    )
