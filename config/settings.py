"""
Settings: Pydantic Settings configuration for Agentic Stack.

Loads configuration from environment variables and .env files.
Use get_settings() for a cached singleton instance.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """LLM provider configuration."""

    model_config = SettingsConfigDict(env_prefix="LLM_", extra="ignore")

    default_model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=128000)
    timeout_seconds: float = Field(default=60.0, ge=1.0)
    max_retries: int = Field(default=3, ge=0, le=10)


class OpenAISettings(BaseSettings):
    """OpenAI API configuration."""

    model_config = SettingsConfigDict(env_prefix="OPENAI_", extra="ignore")

    api_key: SecretStr = Field(default=SecretStr(""))
    organization: str | None = None
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"


class AnthropicSettings(BaseSettings):
    """Anthropic API configuration."""

    model_config = SettingsConfigDict(env_prefix="ANTHROPIC_", extra="ignore")

    api_key: SecretStr = Field(default=SecretStr(""))
    model: str = "claude-3-5-sonnet-20241022"


class DatabaseSettings(BaseSettings):
    """Database configuration."""

    model_config = SettingsConfigDict(env_prefix="DB_", extra="ignore")

    url: str = "postgresql://postgres:password@localhost:5432/agents"
    pool_size: int = Field(default=10, ge=1, le=100)
    max_overflow: int = Field(default=20, ge=0)
    echo: bool = False


class RedisSettings(BaseSettings):
    """Redis configuration."""

    model_config = SettingsConfigDict(env_prefix="REDIS_", extra="ignore")

    url: str = "redis://localhost:6379/0"
    password: SecretStr | None = None
    max_connections: int = Field(default=50, ge=1)
    ttl_seconds: int = Field(default=3600, ge=60)


class VectorStoreSettings(BaseSettings):
    """Vector store configuration."""

    model_config = SettingsConfigDict(env_prefix="VECTOR_", extra="ignore")

    backend: Literal["chroma", "faiss", "pgvector", "pinecone", "qdrant"] = "chroma"
    collection_name: str = "agents"
    persist_directory: str = "./chroma_db"
    embedding_dimensions: int = 1536


class MonitoringSettings(BaseSettings):
    """Monitoring and observability configuration."""

    model_config = SettingsConfigDict(env_prefix="MONITORING_", extra="ignore")

    enable_tracing: bool = True
    enable_metrics: bool = True
    otlp_endpoint: str | None = None
    prometheus_port: int = Field(default=8001, ge=1024, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    sentry_dsn: str | None = None


class AgentSettings(BaseSettings):
    """Agent runtime configuration."""

    model_config = SettingsConfigDict(env_prefix="AGENT_", extra="ignore")

    max_iterations: int = Field(default=10, ge=1, le=100)
    max_concurrent_sessions: int = Field(default=100, ge=1)
    session_ttl_seconds: int = Field(default=3600, ge=60)
    enable_memory: bool = True
    memory_backend: Literal["memory", "redis", "postgres"] = "memory"
    enable_rag: bool = False
    rag_top_k: int = Field(default=5, ge=1, le=50)


class AppSettings(BaseSettings):
    """Main application settings combining all sub-settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application metadata
    app_name: str = "Agentic Stack 2026"
    app_version: str = "0.1.0"
    environment: Literal["development", "testing", "staging", "production"] = "development"
    debug: bool = False
    secret_key: SecretStr = Field(default=SecretStr("change-me-in-production"))

    # Sub-settings
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        return v.lower()

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Get cached application settings singleton."""
    return AppSettings()


def clear_settings_cache() -> None:
    """Clear the settings cache (useful for testing)."""
    get_settings.cache_clear()


if __name__ == "__main__":
    settings = get_settings()
    print(f"Environment: {settings.environment}")
    print(f"Debug: {settings.debug}")
    print(f"Default LLM: {settings.llm.default_model}")
    print(f"Vector backend: {settings.vector_store.backend}")
    print(f"Log level: {settings.monitoring.log_level}")
