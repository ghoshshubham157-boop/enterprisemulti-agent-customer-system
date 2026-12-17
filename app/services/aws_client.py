"""Build OpenRouter configuration from .env settings."""

from app.config import settings


def openrouter_api_key():
    if not settings.openrouter_api_key:
        raise ValueError("Set OPENROUTER_API_KEY in .env")

    return settings.openrouter_api_key