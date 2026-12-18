import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import Field, SecretStr, model_validator
from app.schemas.llm import LLMSchema


class LLMConfigurationError(ValueError):
    pass


class LLMConfig(LLMSchema):
    model: str = Field(min_length=1, max_length=128)
    api_key: SecretStr = Field(repr=False)
    timeout_seconds: float = Field(default=30.0, ge=1, le=120)
    max_response_bytes: int = Field(
        default=1048576, ge=1024, le=4194304
    )
    max_request_bytes: int = Field(
        default=262144, ge=1024, le=1048576
    )

    @model_validator(mode="after")
    def validate_configuration(self):
        key = self.api_key.get_secret_value()

        if (
            not key.strip()
            or len(key) > 4096
            or any(ord(c) < 33 or ord(c) > 126 for c in key)
            or key.lower().startswith(("your_", "replace_", "<"))
            or key.lower() in ("none", "null", "changeme")
        ):
            raise ValueError("Invalid API credential")

        if not self.model.strip() or any(
            c.isspace() for c in self.model
        ):
            raise ValueError("Invalid model identifier")

        return self


def load_llm_config(*, env_path=".env"):
    path = Path(env_path)

    values = (
        dotenv_values(path, interpolate=False)
        if path.is_file()
        else {}
    )

    def get(name):
        return os.environ.get(name, values.get(name))

    key = get("OPENAI_API_KEY")
    model = get("LLM_MODEL")

    if not isinstance(key, str) or not key.strip():
        raise LLMConfigurationError("OPENAI_API_KEY is not configured")

    if not isinstance(model, str) or not model.strip():
        raise LLMConfigurationError("LLM_MODEL is not configured")

    try:
        return LLMConfig(
            model=model,
            api_key=SecretStr(key),
        )
    except ValueError:
        raise LLMConfigurationError(
            "Invalid LLM configuration"
        ) from None
