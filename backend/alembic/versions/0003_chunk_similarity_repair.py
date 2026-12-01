"""repair document_chunks.similarity

Revision ID: 0003_chunk_similarity
Revises: 0002_pgvector
Create Date: 2026-10-20

Background (F-18): the initial migration created ``similarity_monitor``
(``FLOAT NULL``, comment "reserved") while the ORM maps ``similarity``
(``FLOAT NOT NULL``, Python default ``0.0``). PostgreSQL resolves the mapped
column at query time, so every ``DocumentChunk`` query failed on a database
built from migrations only.

Both columns are dead weight in the current code: neither is written or read by
the application (retrieval scores live in memory, ``Passage.similarity``). This
migration therefore reconciles them without inventing or discarding data:

* one column -> rename it and keep every existing value;
* both columns -> merge monitor values into ``similarity`` where it is NULL,
  keep existing ``similarity`` values, then drop the legacy column;
* only ``similarity`` (e.g. a ``create_all`` schema that was stamped) -> no-op.

It also tightens ``document_chunks`` to the ORM's nullability, backfilling only
values the ORM itself defines (0, '', [], timestamps, owner inherited from the
document). Rows with no ``document_id``/inheritable owner abort the migration
with an explicit error instead of being silently modified.

The other tables keep the looser nullability of the initial migration; that is
documented in ``docs/PROJECT_AUDIT.md`` (F-18) and is not repaired here because
those columns are not read back by the ORM and tightening them would require
inventing values for unrelated tables.
"""
import sqlalchemy as sa

from alembic import op

revision = "0003_chunk_similarity"
down_revision = "0002_pgvector"
branch_labels = None
depends_on = None

_TABLE = "document_chunks"

# Columns the ORM declares NOT NULL but the initial migration left nullable.
_TIGHTEN = [
    ("document_id", sa.String(32)),
    ("owner_id", sa.String(32)),
    ("section", sa.String(200)),
    ("embedding_json", sa.JSON()),
    ("similarity", sa.Float()),
    ("token_estimate", sa.Integer()),
    ("created_at", sa.DateTime(timezone=True)),
]


def _columns(bind) -> dict | None:
    inspector = sa.inspect(bind)
    if _TABLE not in inspector.get_table_names():
        return None
    return {c["name"]: c for c in inspector.get_columns(_TABLE)}


def _count(bind, where: str) -> int:
    return int(bind.execute(sa.text(f"SELECT count(*) FROM {_TABLE} WHERE {where}")).scalar())


def upgrade() -> None:
    bind = op.get_bind()
    cols = _columns(bind)
    if cols is None:  # database not initialised yet: 0001 will create everything
        return

    if "similarity" not in cols and "similarity_monitor" in cols:
        # Rename preserves every value in one atomic step on both dialects.
        with op.batch_alter_table(_TABLE) as batch:
            batch.alter_column(
                "similarity_monitor",
                new_column_name="similarity",
                existing_type=sa.Float(),
                existing_nullable=True,
            )
    elif "similarity" in cols and "similarity_monitor" in cols:
        # A partially repaired database: prefer existing similarity values.
        op.execute(
            "UPDATE document_chunks SET similarity = similarity_monitor "
            "WHERE similarity IS NULL AND similarity_monitor IS NOT NULL"
        )
        with op.batch_alter_table(_TABLE) as batch:
            batch.drop_column("similarity_monitor")
    elif "similarity" not in cols:
        with op.batch_alter_table(_TABLE) as batch:
            batch.add_column(sa.Column("similarity", sa.Float(), nullable=True))

    # Rows whose document is gone cannot inherit an owner: fail loudly rather
    # than inventing one (the foreign key normally prevents this).
    orphans = _count(bind, "document_id IS NULL")
    if orphans:
        raise RuntimeError(
            f"{orphans} row(s) in {_TABLE} have no document_id. Repair or delete "
            "them before upgrading: the ORM requires document_id."
        )

    # Backfill only values the ORM itself would have written.
    op.execute("UPDATE document_chunks SET similarity = 0.0 WHERE similarity IS NULL")
    op.execute("UPDATE document_chunks SET section = '' WHERE section IS NULL")
    op.execute("UPDATE document_chunks SET token_estimate = 0 WHERE token_estimate IS NULL")
    op.execute(
        "UPDATE document_chunks SET embedding_json = CAST('[]' AS json) "
        "WHERE embedding_json IS NULL"
    )
    op.execute(
        "UPDATE document_chunks SET created_at = CURRENT_TIMESTAMP WHERE created_at IS NULL"
    )
    op.execute(
        "UPDATE document_chunks SET owner_id = ("
        "  SELECT d.owner_id FROM documents d WHERE d.id = document_chunks.document_id"
        ") WHERE owner_id IS NULL"
    )
    unowned = _count(bind, "owner_id IS NULL")
    if unowned:
        raise RuntimeError(
            f"{unowned} row(s) in {_TABLE} have no owner_id and their document has "
            "none either. Repair them before upgrading."
        )

    with op.batch_alter_table(_TABLE) as batch:
        for name, existing_type in _TIGHTEN:
            batch.alter_column(
                name,
                existing_type=existing_type,
                nullable=False,
                existing_nullable=True,
            )


def downgrade() -> None:
    """Deliberately forward-only.

    Reversing would drop the column the ORM now selects (and any values written
    to it since the repair). A dedicated migration is required if a rollback is
    ever needed; this one leaves the repaired schema in place.
    """
