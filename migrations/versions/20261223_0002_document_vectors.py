"""Keep the search vectors in this database.

Documents indexed before this get a row without vectors. The server computes
those from the stored text after it starts, so no document has to be uploaded
or indexed again.

Going back removes the table. An older version of the application then has no
vectors for any document, and each has to be indexed again.

Revision ID: 0002_document_vectors
Revises: 0001_baseline
Create Date: 2026-12-23

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_document_vectors"
down_revision: Union[str, None] = "0001_baseline"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # SQLite keeps the table when this migration is interrupted after creating
    # it. Only that can have made it, and nothing in it was used yet.
    op.execute("DROP TABLE IF EXISTS document_vectors")
    op.create_table(
        "document_vectors",
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("owner_id", sa.String(length=128), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=512), nullable=True),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("embeddings", sa.LargeBinary(), nullable=True),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id"),
    )
    op.create_index(
        op.f("ix_document_vectors_owner_id"),
        "document_vectors",
        ["owner_id"],
        unique=False,
    )
    # SQLite did not always enforce foreign keys here, so chunks of deleted
    # documents can still be stored. Overwrite their text as well.
    if op.get_context().dialect.name == "sqlite":
        op.execute("PRAGMA secure_delete=ON")
    op.execute(
        "DELETE FROM document_chunks WHERE document_id NOT IN (SELECT id FROM documents)"
    )
    op.execute(
        "INSERT INTO document_vectors (document_id, owner_id, version, metadata) "
        "SELECT id, owner_id, 'migrated', '{}' FROM documents "
        "WHERE id IN (SELECT document_id FROM document_chunks)"
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_document_vectors_owner_id"), table_name="document_vectors")
    op.drop_table("document_vectors")
    # The older version leaves deleted text in the file, so the next start of this
    # one has to rewrite it again (``DatabaseManager.vacuum``).
    if op.get_context().dialect.name == "sqlite":
        op.execute("PRAGMA user_version=0")
