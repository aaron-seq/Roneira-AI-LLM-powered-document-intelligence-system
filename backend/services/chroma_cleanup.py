"""Removes the ChromaDB folder that older versions kept their search index in.

Search uses the application database now. The old folder still holds the text of
every indexed document, sometimes also of deleted ones, so it must not stay.
"""

import asyncio
import logging
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, List, Optional, Tuple

from backend.core.database import DatabaseManager
from backend.repositories.document_repository import ANY_OWNER, DocumentRepository

logger = logging.getLogger(__name__)

_CHUNK_TEXTS = """
SELECT embeddings.embedding_id, texts.string_value
FROM embedding_metadata AS ids
JOIN embeddings ON embeddings.id = ids.id
JOIN embedding_metadata AS texts
  ON texts.id = ids.id AND texts.key = 'chroma:document'
WHERE ids.key = 'document_id' AND ids.string_value = ?
"""

_WITHOUT_DOCUMENT_ID = """
SELECT COUNT(*) FROM embeddings
WHERE NOT EXISTS (
  SELECT 1 FROM embedding_metadata AS ids
  WHERE ids.id = embeddings.id AND ids.key = 'document_id'
)
"""


async def remove_chroma_folder(
    folder: Path, repository: DocumentRepository, db_manager: DatabaseManager
) -> None:
    """Remove the old index if it is this application's and holds nothing new.

    Also removes what older versions left in the database file. Never raises: what
    fails is tried again at the next start.
    """
    store = folder / "chroma.sqlite3"
    try:
        # Also without a folder, or with one that is kept. First, so that a
        # failure here is tried again too.
        await db_manager.vacuum()
        if not store.is_file():
            return
        reason = await _reason_to_keep(store, repository)
        if reason:
            logger.warning("Kept the old search index in %s: %s", folder, reason)
            return
        await asyncio.to_thread(_remove, folder, store)
        logger.info("Removed the old search index in %s", folder)
    except Exception:
        logger.exception(
            "Could not remove what older versions left in the database file and in "
            "%s. It holds text of your documents. The next start tries again.",
            folder,
        )


async def _reason_to_keep(store: Path, repository: DocumentRepository) -> Optional[str]:
    collections = await asyncio.to_thread(_query, store, "SELECT name FROM collections")
    # This application gave every entry the ID of its document.
    (unlabelled,) = await asyncio.to_thread(_query, store, _WITHOUT_DOCUMENT_ID)
    if len(collections) != 1 or unlabelled[0]:
        return "it does not look like the index of this application."
    document_ids = await asyncio.to_thread(
        _query,
        store,
        "SELECT DISTINCT string_value FROM embedding_metadata WHERE key = 'document_id'",
    )
    if not document_ids and collections[0][0] == "documents":
        return None

    known, different = False, []
    for (document_id,) in document_ids:
        if not await repository.get(document_id, owner_id=ANY_OWNER, with_text=False):
            continue  # deleted, or from another database
        known = True
        old = await asyncio.to_thread(_query, store, _CHUNK_TEXTS, document_id)
        chunks = await repository.get_chunks(document_id, owner_id=ANY_OWNER)
        if not set(old) <= {(chunk.id, chunk.content) for chunk in chunks}:
            different.append(document_id)
    if not known:
        return (
            "none of its documents are in this database. Delete the folder if no "
            "other installation uses it."
        )
    if different:
        return (
            "it holds other text than the database for the documents "
            f"{', '.join(different)}. This happens when text was sent to "
            "POST /api/documents/{id}/index on an older version. Search uses the "
            "text in the database now. Send the text again if you still need it, "
            "then delete the folder."
        )
    return None


def _query(store: Path, sql: str, *values: Any) -> List[Tuple[Any, ...]]:
    # Not read-only: SQLite could then not open a file that was in use when the
    # server was killed.
    with closing(
        sqlite3.connect(f"{store.resolve().as_uri()}?mode=rw", uri=True)
    ) as connection:
        return connection.execute(sql, values).fetchall()


def _remove(folder: Path, store: Path) -> None:
    segments = {name for (name,) in _query(store, "SELECT id FROM segments")}
    for entry in folder.iterdir():
        if entry.name in segments and entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
    # The main file last: without it the next start would not look here again.
    for suffix in ("-wal", "-shm", "-journal", ""):
        store.with_name(store.name + suffix).unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass  # other files are in it, or it is a mounted volume
