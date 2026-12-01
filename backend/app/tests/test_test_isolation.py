"""Regression guard: the test suite must never touch the development database."""
import os


def test_test_database_is_temporary_and_isolated():
    from app.core.config import get_settings

    url = get_settings().database_url
    external = os.environ.get("DOCUMIND_TEST_DATABASE_URL", "").strip()
    if external:
        # Migration runs opt into a disposable PostgreSQL database explicitly;
        # it still must never be the development database.
        assert url == external
        assert "app/storage/documind.db" not in url
        return
    # A fresh temp DB per run, from the conftest-prefixed temp dir.
    assert "documind-tests-" in url
    assert url.endswith("documind-test.db")
    # Never the development default location.
    assert "app/storage/documind.db" not in url


def test_storage_is_temporary():
    assert "documind-tests-" in os.environ["STORAGE_DIR"]


def test_environment_is_test():
    os.environ.setdefault("ENVIRONMENT", "test")
    from app.core.config import get_settings

    assert get_settings().environment == "test"
