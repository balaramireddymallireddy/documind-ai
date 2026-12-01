"""Schema guards for the embedding-identity columns added by migration 0004.

Two pure, read-only helpers are exposed:

* :func:`missing_embedding_identity_columns` reports which required
  ``table.column`` pairs the connected database does not have;
* :func:`migration_required_message` renders that list as an operator-facing
  readiness reason.

They exist because loading a ``Document``/``DocumentChunk`` entity selects every
mapped column: on a database where ``0004_embedding_identity`` has not been
applied, such a query fails with an opaque SQL error. The callers
(``app.services.embedding_status``, ``app.api.v1.documents``) therefore ask this
module first and fall back to a column-free query path.

Nothing here creates, alters, migrates or caches schema, and nothing writes to
the database. Inspection is the only operation performed.
"""
from __future__ import annotations

from sqlalchemy import inspect
from sqlalchemy.engine import Connection, Engine

#: Columns migration ``0004_embedding_identity`` adds, in report order.
IDENTITY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("documents", "embedding_model"),
    ("document_chunks", "embedding_model"),
)
"""``(table, column)`` pairs a fully migrated schema must provide."""


def missing_embedding_identity_columns(bind: Engine | Connection) -> list[str]:
    """Return the ``"table.column"`` names absent from ``bind``.

    ``bind`` is whatever ``Session.get_bind()`` returns: an :class:`Engine` or a
    :class:`Connection`. The list is empty only when every column in
    :data:`IDENTITY_COLUMNS` exists, and it is always in that declared order, so
    the result is deterministic and safe to serialise as JSON.

    An absent table reports its required column as missing rather than raising:
    this function is the guard that lets callers avoid touching columns that may
    not exist yet. Genuine inspection/database failures (unreachable server,
    insufficient privileges) propagate instead of being flattened into an empty
    list, because reporting a broken connection as a healthy schema would be
    worse than failing.
    """
    inspector = inspect(bind)
    tables = set(inspector.get_table_names())
    missing: list[str] = []
    for table, column in IDENTITY_COLUMNS:
        if table not in tables:
            missing.append(f"{table}.{column}")
            continue
        columns = {col["name"] for col in inspector.get_columns(table)}
        if column not in columns:
            missing.append(f"{table}.{column}")
    return missing


def migration_required_message(missing: list[str]) -> str:
    """Render ``missing`` as one operator-facing reason string.

    The message names the absent entries and points at the migration that adds
    them (``0004_embedding_identity``). It also records the sequence used
    historically for ``create_all``-born databases (which have no
    ``alembic_version`` table): stamp ``0003_chunk_similarity``, then upgrade.
    It is advice only — no command is executed here, and the operator is told to
    review the migration against a copy of the database first.
    """
    columns = ", ".join(missing) if missing else "the embedding-identity columns"
    return (
        f"The database schema is missing {columns}. "
        "Vector-space attribution, index status and the documents list cannot be "
        "trusted until those columns exist. "
        "Migration 0004_embedding_identity adds them; the documented remedy is "
        "`alembic upgrade head`, and a database created by "
        "Base.metadata.create_all (which has no alembic_version table) was "
        "stamped `0003_chunk_similarity` first. "
        "Review the migration against a copy of the database before running it "
        "against a live one."
    )
