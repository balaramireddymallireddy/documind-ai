"""Production configuration must fail closed on insecure or placeholder values."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import Settings, validate_settings

BACKEND = Path(__file__).resolve().parents[2]


def _prod(**overrides):
    base = dict(
        environment="production",
        database_url="postgresql+psycopg://documind:secret@db:5432/documind",
        jwt_secret="a" * 48,
        llm_provider="openai_compatible",
        llm_base_url="https://api.example.com",
        llm_api_key="test-key",
        embedding_provider="openai_compatible",
        embedding_base_url="https://api.example.com",
        embedding_api_key="test-key",
    )
    base.update(overrides)
    return Settings(**base)


def test_placeholder_jwt_secret_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(jwt_secret="generate-a-long-random-string"))
    assert "JWT_SECRET" in str(exc.value)


def test_default_change_me_secret_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(jwt_secret="CHANGE_ME_IN_PRODUCTION"))
    assert "JWT_SECRET" in str(exc.value)


def test_short_jwt_secret_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(jwt_secret="short-secret"))
    assert "at least 32" in str(exc.value)


def test_unsafe_jwt_algorithm_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(jwt_algorithm="none"))
    assert "JWT_ALGORITHM" in str(exc.value)


def test_mock_llm_is_rejected_in_production():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(llm_provider="mock"))
    assert "LLM_PROVIDER=mock" in str(exc.value)


def test_mock_embeddings_are_rejected_in_production():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(embedding_provider="mock"))
    assert "EMBEDDING_PROVIDER=mock" in str(exc.value)


def test_strong_production_config_passes():
    validate_settings(_prod())


def test_unconfigured_openai_llm_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(llm_base_url="", llm_api_key=""))
    assert "LLM_BASE_URL" in str(exc.value)


def test_unconfigured_embeddings_are_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(embedding_base_url="", embedding_api_key=""))
    assert "EMBEDDING_BASE_URL" in str(exc.value)


def test_unknown_provider_names_are_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(llm_provider="some-proxy"))
    assert "LLM_PROVIDER must be" in str(exc.value)


def test_opencode_without_a_base_url_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(_prod(llm_provider="opencode", opencode_base_url=""))
    assert "OPENCODE_BASE_URL" in str(exc.value)


def test_development_defaults_still_start():
    # The development/test path intentionally allows mock providers and the
    # built-in secret so the quick-start and test suite keep working.
    validate_settings(Settings(environment="test"))


def test_invalid_vector_backend_is_rejected():
    with pytest.raises(RuntimeError) as exc:
        validate_settings(Settings(vector_backend="ann"))
    assert "VECTOR_BACKEND" in str(exc.value)


def test_valid_vector_backends_are_accepted():
    for backend in ("auto", "pgvector", "json"):
        validate_settings(Settings(vector_backend=backend))


def test_comma_separated_list_settings_are_accepted():
    s = Settings(cors_origins="http://localhost:5173,http://localhost:8080")
    assert s.cors_origins == ["http://localhost:5173", "http://localhost:8080"]


def test_json_list_settings_are_still_accepted():
    s = Settings(cors_origins='["http://a.example", "http://b.example"]')
    assert s.cors_origins == ["http://a.example", "http://b.example"]


def test_documented_env_example_parses():
    env_example = Path(__file__).resolve().parents[3] / ".env.example"
    s = Settings(_env_file=str(env_example))
    assert "http://localhost:8080" in s.cors_origins


def _import_main_env(**extra):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "ENVIRONMENT": "production",
        "JWT_SECRET": "a" * 48,
        "DATABASE_URL": "postgresql+psycopg://documind:secret@db:5432/documind",
        "LLM_PROVIDER": "openai_compatible",
        "LLM_BASE_URL": "https://api.example.com",
        "LLM_API_KEY": "test-key",
        "EMBEDDING_PROVIDER": "openai_compatible",
        "EMBEDDING_BASE_URL": "https://api.example.com",
        "EMBEDDING_API_KEY": "test-key",
    }
    env.update(extra)
    return subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_app_refuses_to_import_with_a_placeholder_production_secret():
    result = _import_main_env(JWT_SECRET="generate-a-long-random-string")
    assert result.returncode != 0, "production import must fail closed"
    assert "JWT_SECRET" in result.stderr


def test_app_imports_with_a_valid_production_config():
    result = _import_main_env()
    assert result.returncode == 0, result.stderr
