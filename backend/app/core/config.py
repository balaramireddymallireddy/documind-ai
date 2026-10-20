from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment / .env.

    Only values, never secrets, may appear in logs.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "DocuMind AI"
    version: str = "1.0.0"
    environment: str = "development"  # development | test | production

    # Database. Postgres+pgvector in production; SQLite fallback for local tests.
    database_url: str = "sqlite:///./app/storage/documind.db"

    # Auth
    jwt_secret: str = "CHANGE_ME_IN_PRODUCTION"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24
    rate_limit_per_minute: int = 30
    upload_rate_limit_per_minute: int = 20
    chat_rate_limit_per_minute: int = 60

    # Development-only authentication bypass. NEVER enable outside an
    # isolated local testing environment: requests are handled as one
    # synthetic user without a password. Refused at startup in production.
    auth_bypass_enabled: bool = False
    auth_bypass_user_email: str = "dev-bypass@documind.app"
    auth_bypass_display_name: str = "Dev Bypass"

    # Storage
    storage_dir: str = "./app/storage"
    max_upload_mb: int = 25
    allowed_extensions: list[str] = ["pdf", "txt", "md", "docx"]

    # Retrieval / chunking
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_top_k: int = 6
    retrieval_min_score: float = 0.15
    # Hybrid is the default: reciprocal-rank-fusing lexical matches into the
    # vector candidates prevents a large newer document that happens to be
    # less relevant from crowding an older document's answer out of top_k.
    # Vector-only remains available for deployments that want pure embeddings.
    retrieval_mode: str = "hybrid"  # vector | hybrid
    rrf_k: int = 60

    # Context / generation budgets
    max_context_chunks: int = 6
    max_answer_tokens: int = 1024
    llm_timeout_seconds: int = 60

    # Providers. "openai_compatible" hits any OpenAI-style API; "mock" is the
    # deterministic provider used in tests. "opencode" talks to a locally
    # running OpenCode headless server (opencode serve) via its documented
    # /config/providers + /session/{id}/message API; credentials stay inside
    # OpenCode's own storage and are never read or proxied by this app.
    llm_provider: str = "mock"
    llm_model: str = "mock-answer-1"
    llm_base_url: str = ""
    llm_api_key: str = ""

    # OpenCode integration. The server must already be running (opencode serve
    # --port 3000). OPENCODE_ALLOWED_MODELS, when set, restricts catalogue
    # entries further; empty means every model the catalogue exposes may be
    # selected explicitly. Automatic mode always resolves to a verified-free
    # model (or OPENCODE_DEFAULT_MODEL if approved) and never a paid/unknown
    # one; unavailable AI always falls back to the deterministic generator.
    opencode_base_url: str = "http://127.0.0.1:3000"
    opencode_default_model: str = ""
    opencode_allowed_models: list[str] = []
    opencode_agent: str = "build"

    embedding_provider: str = "mock"
    embedding_model: str = "mock-embed-1"
    embedding_dimensions: int = 256
    embedding_base_url: str = ""
    embedding_api_key: str = ""

    # Optional reranker ("none" or "openai_compatible")
    rerank_provider: str = "none"

    # CORS
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:4173"]

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()


def validate_settings(s: Settings) -> None:
    """Refuse to start with insecure production configuration."""
    problems = []
    if s.is_production:
        if s.jwt_secret in ("", "CHANGE_ME_IN_PRODUCTION"):
            problems.append("JWT_SECRET must be set in production")
        if not s.database_url.startswith(("postgresql", "postgres")):
            problems.append("DATABASE_URL must be PostgreSQL in production")
        if s.llm_provider == "mock" and s.environment == "production" and not s.llm_base_url:
            problems.append("LLM provider is unconfigured; set LLM_PROVIDER/LLM_BASE_URL/LLM_API_KEY")
        if s.auth_bypass_enabled:
            problems.append("AUTH_BYPASS_ENABLED must never be true in production")
    if problems:
        raise RuntimeError("Invalid configuration: " + "; ".join(problems))
