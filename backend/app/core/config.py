import json
from functools import lru_cache
from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Values that ship in documentation/examples or are otherwise public. They must
# never be accepted as a production JWT signing key.
PLACEHOLDER_JWT_SECRETS = {
    "change_me_in_production",
    "generate-a-long-random-string",
    "change-me-in-production",
    "changeme",
    "secret",
    "dev-only-secret",
    "dev-local-secret-change-me",
}
MIN_JWT_SECRET_LENGTH = 32
ALLOWED_JWT_ALGORITHMS = {"HS256", "HS384", "HS512"}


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
    evaluation_rate_limit_per_minute: int = 6

    # Development-only authentication bypass. NEVER enable outside an
    # isolated local testing environment: requests are handled as one
    # synthetic user without a password. Refused at startup in production.
    auth_bypass_enabled: bool = False
    auth_bypass_user_email: str = "dev-bypass@documind.app"
    auth_bypass_display_name: str = "Dev Bypass"

    # Storage
    storage_dir: str = "./app/storage"
    max_upload_mb: int = 25
    allowed_extensions: Annotated[list[str], NoDecode] = ["pdf", "txt", "md", "docx"]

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
    # Vector storage backend.
    #   auto     - pgvector when the database offers it, else JSON + Python cosine
    #   pgvector - prefer pgvector, still fall back (with a warning) if absent
    #   json     - always use the portable JSON embeddings path
    # The JSON representation is always written, so switching backends never
    # loses data and SQLite/tests keep working unchanged.
    vector_backend: str = "auto"  # auto | pgvector | json
    # Rows fetched from the ANN index before score filtering/RRF fusion.
    vector_candidate_limit: int = 200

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
    opencode_allowed_models: Annotated[list[str], NoDecode] = []
    opencode_agent: str = "build"

    # "mock" (tests/dev), "sentence_transformers" (local open-source model),
    # or "openai_compatible" (remote API). Switching provider/model/dimensions
    # changes the embedding signature; stored vectors are never compared across
    # signatures, so documents must be re-indexed after a switch. For
    # openai_compatible the canonical EMBEDDING_BASE_URL is part of the
    # signature too: the same model name and width served by another endpoint
    # is a different vector space.
    embedding_provider: str = "mock"
    embedding_model: str = "mock-embed-1"
    embedding_dimensions: int = 256
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    # sentence_transformers only: CPU is the safe default; "mps" is available
    # on Apple silicon. Encode batching trades memory for throughput.
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    # True refuses to download weights at request time: warm the model
    # explicitly (preload_embedding_model) before serving traffic. False lets
    # the first embedding call fetch them, which is convenient for a one-off
    # evaluation but not for a request path.
    embedding_local_files_only: bool = False
    # Migration aid only. When true, the endpoint-less generation-1 signature
    # (provider:model:dimensions) is also accepted for openai_compatible, which
    # asserts that existing vectors came from the endpoint now configured. The
    # endpoint was never recorded, so this cannot be verified; leave it off
    # unless every stored vector is known to come from EMBEDDING_BASE_URL.
    embedding_trust_legacy_signatures: bool = False

    # Optional reranker ("none" or "openai_compatible")
    rerank_provider: str = "none"

    # CORS
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173", "http://localhost:4173"]

    @field_validator("cors_origins", "allowed_extensions", "opencode_allowed_models", mode="before")
    @classmethod
    def _split_list_env(cls, value):
        """Accept both JSON arrays and the documented comma-separated form."""
        if not isinstance(value, str):
            return value
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            return json.loads(raw)
        return [part.strip() for part in raw.split(",") if part.strip()]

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
        secret = (s.jwt_secret or "").strip()
        if not secret:
            problems.append("JWT_SECRET must be set in production")
        elif secret.lower() in PLACEHOLDER_JWT_SECRETS:
            problems.append("JWT_SECRET must not be a documented placeholder")
        elif len(secret) < MIN_JWT_SECRET_LENGTH:
            problems.append(
                f"JWT_SECRET must be at least {MIN_JWT_SECRET_LENGTH} characters in production"
            )
        if s.jwt_algorithm not in ALLOWED_JWT_ALGORITHMS:
            problems.append(
                "JWT_ALGORITHM must be one of " + ", ".join(sorted(ALLOWED_JWT_ALGORITHMS))
            )
        if not s.database_url.startswith(("postgresql", "postgres")):
            problems.append("DATABASE_URL must be PostgreSQL in production")
        # Mock providers are deterministic stand-ins: refusing them in
        # production prevents shipping a deployment whose "AI" answers are
        # generated locally and whose embeddings are hash vectors.
        if s.llm_provider == "mock":
            problems.append("LLM_PROVIDER=mock is not permitted in production")
        elif s.llm_provider == "openai_compatible":
            if not s.llm_base_url or not s.llm_api_key:
                problems.append("LLM_BASE_URL and LLM_API_KEY are required for openai_compatible")
        elif s.llm_provider == "opencode":
            if not s.opencode_base_url:
                problems.append("OPENCODE_BASE_URL is required when LLM_PROVIDER=opencode")
        else:
            problems.append("LLM_PROVIDER must be openai_compatible, opencode, or mock (dev/test)")
        if s.embedding_provider == "mock":
            problems.append("EMBEDDING_PROVIDER=mock is not permitted in production")
        elif s.embedding_provider == "openai_compatible":
            if not s.embedding_base_url or not s.embedding_api_key:
                problems.append(
                    "EMBEDDING_BASE_URL and EMBEDDING_API_KEY are required for openai_compatible"
                )
        elif s.embedding_provider == "sentence_transformers":
            if not s.embedding_model or s.embedding_model.startswith("mock-"):
                problems.append(
                    "EMBEDDING_MODEL must name a sentence-transformers model in production"
                )
            if s.embedding_dimensions <= 0:
                problems.append("EMBEDDING_DIMENSIONS must be positive")
        else:
            problems.append(
                "EMBEDDING_PROVIDER must be sentence_transformers, openai_compatible "
                "or mock (dev/test)"
            )
        if s.auth_bypass_enabled:
            problems.append("AUTH_BYPASS_ENABLED must never be true in production")
    # A typo here would silently disable SQL vector ranking in any environment.
    if s.vector_backend not in {"auto", "pgvector", "json"}:
        problems.append("VECTOR_BACKEND must be auto, pgvector, or json")
    # A typo here would silently make every embedding call fail at request time.
    if s.embedding_provider not in {"mock", "sentence_transformers", "openai_compatible"}:
        problems.append(
            "EMBEDDING_PROVIDER must be mock, sentence_transformers or openai_compatible"
        )
    if int(s.embedding_dimensions) <= 0:
        problems.append("EMBEDDING_DIMENSIONS must be positive")
    if problems:
        raise RuntimeError("Invalid configuration: " + "; ".join(problems))
