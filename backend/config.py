"""
Application settings loaded from .env via pydantic-settings.

All configuration is read from environment variables. Never hardcode values here.
Add new variables to .env.example whenever you add them here.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── IBM watsonx.ai ──────────────────────────────────────────────────────────
    watsonx_api_key: str = Field(default="", description="IBM Cloud API key")
    watsonx_project_id: str = Field(default="", description="watsonx.ai project ID")
    watsonx_url: str = Field(
        default="https://us-south.ml.cloud.ibm.com",
        description="watsonx.ai regional endpoint",
    )

    # ── Models ──────────────────────────────────────────────────────────────────
    granite_model_id: str = Field(
        default="ibm/granite-4-h-small",
        description="Granite generation model ID (confirmed available on WML instance)",
    )
    embedding_model_id: str = Field(
        default="ibm/slate-30m-english-rtrvr-v2",
        description="IBM retrieval embedding model (confirmed available on WML instance)",
    )
    reranker_model_id: str = Field(
        default="cross-encoder/ms-marco-minilm-l-12-v2",
        description="Reranker model (available on watsonx.ai — disabled until Phase 4 QA)",
    )
    watsonx_api_version: str = Field(
        default="2023-05-29",
        description="watsonx.ai API version date parameter",
    )

    # ── Vector store ────────────────────────────────────────────────────────────
    chroma_db_path: str = Field(
        default="./data/chroma_db",
        description="Path to ChromaDB persistent directory",
    )

    # ── Development ─────────────────────────────────────────────────────────────
    mock_mode: bool = Field(
        default=True,
        description=(
            "When True, skip IBM calls and return fixture responses. "
            "Safe default for new installs without credentials."
        ),
    )
    log_level: str = Field(default="INFO")

    # ── API ─────────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    cors_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173",
        description="Comma-separated list of allowed CORS origins",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    # ── Conversation history ─────────────────────────────────────────────────────
    conversation_max_turns: int = Field(
        default=3,
        description="Number of previous turns injected into the prompt",
    )
    conversation_db_path: str = Field(default="./data/conversation.db")

    # ── Feedback ────────────────────────────────────────────────────────────────
    feedback_db_path: str = Field(default="./data/feedback.db")

    @property
    def has_watsonx_credentials(self) -> bool:
        """True when both IBM credentials are present and non-empty."""
        return bool(self.watsonx_api_key and self.watsonx_project_id)


# Single shared instance imported everywhere
settings = Settings()
