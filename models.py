"""Predefined model registry and provider factory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


class ModelConfigurationError(ValueError):
    """Raised for invalid or unavailable model configuration."""


@dataclass(frozen=True)
class PredefinedModel:
    key: str
    label: str
    provider: str
    model_id: str
    description: str


# This is intentionally the only model allow-list accepted by NARRATHEX.
PREDEFINED_MODELS: dict[str, PredefinedModel] = {
    "gemini-3-flash": PredefinedModel(
        key="gemini-3-flash",
        label="Gemini 3.5 Flash",
        provider="gemini",
        model_id="gemini-3.5-flash",
        description="Closed-source Google Gemini 3.5 Flash model",
    ),
    "gemini-3-lite": PredefinedModel(
        key="gemini-3-lite",
        label="Gemini 3.5 Flash Lite",
        provider="gemini",
        model_id="gemini-3.5-flash-lite",
        description="Closed-source fast Google Gemini 3.5 Lite model",
    ),
    "groq-llama": PredefinedModel(
        key="groq-llama",
        label="Groq GPT OSS 20B",
        provider="groq",
        model_id="openai/gpt-oss-20b",
        description="Open-source model served by Groq",
    ),
    "ollama-local": PredefinedModel(
        key="ollama-local",
        label="Ollama Llama 3.2",
        provider="ollama",
        model_id="llama3.2",
        description="Fastest lightweight local open-source model",
    ),
}


def get_predefined_model(model_key: str) -> Any:
    """Validate a key and build the corresponding Agno provider model."""
    if model_key not in PREDEFINED_MODELS:
        allowed = ", ".join(PREDEFINED_MODELS)
        raise ModelConfigurationError(
            f"Unknown model '{model_key}'. Choose one of: {allowed}"
        )

    config = PREDEFINED_MODELS[model_key]

    if config.provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ModelConfigurationError(
                "GEMINI_API_KEY is missing. Add it to .env or VS Code environment."
            )
        try:
            from agno.models.google import Gemini

            return Gemini(
                id=config.model_id,
                api_key=api_key,
                temperature=0.6,
                max_output_tokens=2200,
            )
        except ImportError as exc:
            raise ModelConfigurationError(
                "Gemini provider is unavailable. Reinstall requirements and check Agno."
            ) from exc

    if config.provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ModelConfigurationError(
                "GROQ_API_KEY is missing. Add it to .env or VS Code environment."
            )
        try:
            from agno.models.groq import Groq

            return Groq(id=config.model_id, api_key=api_key)
        except ImportError as exc:
            raise ModelConfigurationError(
                "Groq provider is unavailable. Reinstall requirements and check Agno."
            ) from exc

    if config.provider == "ollama":
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        try:
            from agno.models.ollama import Ollama

            return Ollama(id=config.model_id, host=host)
        except ImportError as exc:
            raise ModelConfigurationError(
                "Ollama provider is unavailable. Reinstall requirements and check Agno."
            ) from exc

    raise ModelConfigurationError(f"Unsupported provider: {config.provider}")

