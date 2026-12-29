"""Application configuration.

All settings are read from environment variables (and ``.env``) via
:class:`pydantic_settings.BaseSettings`. Nothing that should be configurable
is hard-coded: model names, prices, providers, budgets, and retention all
come from configuration.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class InvalidProviderError(ValueError):
    """Raised when :attr:`Settings.llm_provider` is not a supported backend.

    The message lives on the exception class (tryceratops TRY003) rather than
    at the raise site.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"invalid llm_provider: {provider!r}")


class Settings(BaseSettings):
    """Platform-wide configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- Application ----
    app_name: str = Field("agentic-platform", alias="APP_NAME")
    app_version: str = Field("0.1.0", alias="APP_VERSION")
    env: str = Field("development", alias="ENV")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # ---- Session store ----
    session_db_path: str = Field("data/sessions.db", alias="SESSION_DB_PATH")
    max_history_messages: int = Field(40, alias="MAX_HISTORY_MESSAGES")

    # ---- API ----
    api_host: str = Field("0.0.0.0", alias="API_HOST")
    api_port: int = Field(8000, alias="API_PORT")

    # ---- Auth (JWT) ----
    jwt_secret_key: str = Field(
        "dev-insecure-secret-change-me-before-production-32b",
        alias="JWT_SECRET_KEY",
    )
    jwt_algorithm: str = Field("HS256", alias="JWT_ALGORITHM")
    jwt_access_token_expire_minutes: int = Field(30, alias="JWT_ACCESS_TOKEN_EXPIRE_MINUTES")

    # ---- LLM / ModelGateway ----
    # Provider is configuration-only so Anthropic can be swapped for
    # AWS Bedrock/AgentCore without code changes (Phase 9).
    llm_provider: str = Field("gemini", alias="LLM_PROVIDER")
    llm_model: str = Field("gemini-3.5-flash-lite", alias="LLM_MODEL")
    llm_temperature: float = Field(0.0, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(4096, alias="LLM_MAX_TOKENS")
    llm_timeout_seconds: float = Field(60.0, alias="LLM_TIMEOUT_SECONDS")
    gemini_api_key: str | None = Field(None, alias="GEMINI_API_KEY")
    anthropic_api_key: str | None = Field(None, alias="ANTHROPIC_API_KEY")
    aws_region: str = Field("us-east-1", alias="AWS_REGION")
    aws_access_key_id: str | None = Field(None, alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = Field(None, alias="AWS_SECRET_ACCESS_KEY")

    # ---- Human approval policy ----
    # A tool needs approval when ANY of its manifest tags is listed in
    # APPROVAL_REQUIRED_TAGS, or its name is in APPROVAL_REQUIRED_TOOLS.
    # Default: only ``destructive`` tools (mail.send, git.push, git.pr) plus the
    # local git writes, whose target path is chosen by the model anywhere on the
    # machine. Set APPROVAL_REQUIRED_TAGS=write,destructive to ask for every write.
    approval_required_tags: str = Field("destructive", alias="APPROVAL_REQUIRED_TAGS")
    approval_required_tools: str = Field(
        "git.clone,git.branch,git.commit,code.debug,code.test", alias="APPROVAL_REQUIRED_TOOLS"
    )

    # ---- RAG knowledge base / uploads ----
    # Same variable the RAG MCP server reads, so uploaded files are searchable.
    rag_kb_dir: str = Field("data/kb", alias="RAG_KB_DIR")
    max_upload_mb: int = Field(10, alias="MAX_UPLOAD_MB")
    max_pdf_pages: int = Field(300, alias="MAX_PDF_PAGES")

    # ---- Cost / budgets ----
    default_session_budget_usd: float = Field(10.0, alias="DEFAULT_SESSION_BUDGET_USD")

    # ---- Observability ----
    otel_service_name: str = Field("agentic-platform", alias="OTEL_SERVICE_NAME")
    otel_exporter_otlp_endpoint: str | None = Field(None, alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    prometheus_port: int = Field(9090, alias="PROMETHEUS_PORT")

    # ---- Retention ----
    # Full payloads are retained only for this many hours (rule 7).
    full_payload_retention_hours: int = Field(24, alias="FULL_PAYLOAD_RETENTION_HOURS")

    @property
    def approval_tags(self) -> set[str]:
        """Manifest tags that require human approval."""
        return {tag.strip() for tag in self.approval_required_tags.split(",") if tag.strip()}

    @property
    def approval_tools(self) -> set[str]:
        """Tool names that always require human approval."""
        return {tool.strip() for tool in self.approval_required_tools.split(",") if tool.strip()}

    @field_validator("llm_provider")
    @classmethod
    def _validate_provider(cls, value: str) -> str:
        allowed = {"fake", "gemini", "anthropic", "bedrock"}
        if value not in allowed:
            raise InvalidProviderError(value)
        return value


# All fields carry defaults (or are read from env), so Settings() is valid at
# runtime. mypy cannot infer the alias-based constructor without the pydantic
# mypy plugin, which crashes in this environment (pydantic 2.14), hence the
# targeted ignore below.
settings = Settings()  # type: ignore[call-arg]
