"""Configuration and LLM provider registry for AgentBench."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderSpec(BaseModel):
    """Configuration metadata for an LLM provider supported via LiteLLM."""

    name: str
    litellm_prefix: str
    env_key: str
    default_model: str
    supported_models: list[str]
    supports_tool_calling: bool = True
    supports_json_mode: bool = True
    rate_limit_rpm: int = 120
    cost_per_1k_input_usd: float = 0.001
    cost_per_1k_output_usd: float = 0.002


PROVIDER_REGISTRY: dict[str, ProviderSpec] = {
    "openai": ProviderSpec(
        name="openai",
        litellm_prefix="openai",
        env_key="OPENAI_API_KEY",
        default_model="openai/gpt-4o-mini",
        supported_models=[
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1",
            "openai/gpt-4.1-mini",
        ],
        rate_limit_rpm=500,
        cost_per_1k_input_usd=0.00015,
        cost_per_1k_output_usd=0.0006,
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        litellm_prefix="anthropic",
        env_key="ANTHROPIC_API_KEY",
        default_model="anthropic/claude-3-5-haiku-latest",
        supported_models=[
            "anthropic/claude-3-5-sonnet-latest",
            "anthropic/claude-3-5-haiku-latest",
            "anthropic/claude-3-7-sonnet-latest",
        ],
        rate_limit_rpm=300,
        cost_per_1k_input_usd=0.0008,
        cost_per_1k_output_usd=0.004,
    ),
    "google": ProviderSpec(
        name="google",
        litellm_prefix="gemini",
        env_key="GEMINI_API_KEY",
        default_model="gemini/gemini-2.0-flash",
        supported_models=[
            "gemini/gemini-2.0-flash",
            "gemini/gemini-2.5-flash",
            "gemini/gemini-2.5-pro",
        ],
        rate_limit_rpm=360,
        cost_per_1k_input_usd=0.0001,
        cost_per_1k_output_usd=0.0004,
    ),
    "groq": ProviderSpec(
        name="groq",
        litellm_prefix="groq",
        env_key="GROQ_API_KEY",
        default_model="groq/llama-3.3-70b-versatile",
        supported_models=[
            "groq/llama-3.3-70b-versatile",
            "groq/llama-3.1-8b-instant",
            "groq/mixtral-8x7b-32768",
        ],
        rate_limit_rpm=240,
        cost_per_1k_input_usd=0.00059,
        cost_per_1k_output_usd=0.00079,
    ),
}


def resolve_provider(model: str) -> ProviderSpec:
    """Resolve a LiteLLM model identifier to its registered ProviderSpec."""
    lowered = model.lower()
    for spec in PROVIDER_REGISTRY.values():
        if lowered.startswith(f"{spec.litellm_prefix}/") or lowered.startswith(f"{spec.name}/"):
            return spec
    if "gpt" in lowered or lowered.startswith("o1") or lowered.startswith("o3"):
        return PROVIDER_REGISTRY["openai"]
    if "claude" in lowered:
        return PROVIDER_REGISTRY["anthropic"]
    if "gemini" in lowered:
        return PROVIDER_REGISTRY["google"]
    if "llama" in lowered or "mixtral" in lowered:
        return PROVIDER_REGISTRY["groq"]
    raise ValueError(
        f"Unsupported model '{model}'. Registered providers: {list(PROVIDER_REGISTRY.keys())}"
    )


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="AGENTBENCH_",
        extra="ignore",
    )

    app_name: str = "AgentBench"
    environment: str = "development"
    database_url: str = Field(
        default="postgresql+asyncpg://agentbench:agentbench@localhost:5432/agentbench",
        validation_alias="DATABASE_URL",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        validation_alias="REDIS_URL",
    )
    default_max_steps: int = 8
    default_concurrency: int = 16
    judge_model: str = "openai/gpt-4o-mini"
    sandbox_mode: str = "subprocess"
    execution_timeout_seconds: int = 15
    offline_simulation: bool = False
    cache_ttl_seconds: int = 3600
    regression_pass_rate_drop_threshold: float = 0.03
    regression_p_value_threshold: float = 0.05

    # Hybrid scoring defaults (tuned by calibration pipeline)
    deterministic_weight: float = 0.60
    judge_weight: float = 0.40
    pass_threshold: float = 0.70

    def model_dump_safe(self) -> dict[str, Any]:
        """Return config dict suitable for logging without secrets."""
        return {
            "app_name": self.app_name,
            "environment": self.environment,
            "default_max_steps": self.default_max_steps,
            "default_concurrency": self.default_concurrency,
            "judge_model": self.judge_model,
            "sandbox_mode": self.sandbox_mode,
            "offline_simulation": self.offline_simulation,
            "providers": list(PROVIDER_REGISTRY.keys()),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
