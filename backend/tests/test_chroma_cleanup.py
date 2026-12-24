"""Removing the search index that older versions kept in a ChromaDB folder."""

import shutil
import sqlite3
from contextlib import closing

import pytest

from backend.services import chroma_cleanup
from backend.services.chroma_cleanup import remove_chroma_folder

SEGMENT = "04115ec9-467d-4ae2-bf3e-ff01bddbad50"

#: The tables of ChromaDB 1.5.9 that matter here, as that version creates them.
SCHEMA = """
CREATE TABLE "collections" (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, dimension INTEGER,
    database_id TEXT NOT NULL, config_json_str TEXT, schema_str TEXT,
    UNIQUE (name, database_id)
);
CREATE TABLE "segments" (
    id TEXT PRIMARY KEY, type TEXT NOT NULL, scope TEXT NOT NULL,
    collection TEXT REFERENCES collection(id) NOT NULL
);
CREATE TABLE embeddings (
    id INTEGER PRIMARY KEY, segment_id TEXT NOT NULL, embedding_id TEXT NOT NULL,
    seq_id BLOB NOT NULL, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (segment_id, embedding_id)
);
CREATE TABLE embedding_metadata (
    id INTEGER REFERENCES embeddings(id), key TEXT NOT NULL, string_value TEXT,
    int_value INTEGER, float_value REAL, bool_value INTEGER, PRIMARY KEY (id, key)
);
"""


def _chroma_folder(folder, documents, collections=("documents",)):
    """A folder holding these texts: ``{document id: [chunk, ...]}``."""
    (folder / SEGMENT).mkdir(parents=True)
    (folder / SEGMENT / "data_level0.bin").write_bytes(b"vectors")
    with closing(sqlite3.connect(folder / "chroma.sqlite3")) as store, store:
        store.executescript(SCHEMA)
        for name in collections:
            store.execute(
                "INSERT INTO collections (id, name, database_id) VALUES (?, ?, 'd')",
                (name, name),
            )
        store.executemany(
            "INSERT INTO segments VALUES (?, 'type', 'scope', 'documents')",
            [(SEGMENT,), ("not-a-folder",)],
        )
        row = 0
        for document_id, texts in documents.items():
            for index, text in enumerate(texts):
                row += 1
                store.execute(
                    "INSERT INTO embeddings (id, segment_id, embedding_id, seq_id) "
                    "VALUES (?, 'not-a-folder', ?, ?)",
                    (row, f"{document_id}_chunk_{index}", row),
                )
                store.executemany(
                    "INSERT INTO embedding_metadata (id, key, string_value) "
                    "VALUES (?, ?, ?)",
                    [
                        (row, "chroma:document", text),
                        (row, "document_id", document_id),
                        (row, "owner_id", "owner"),
                    ],
                )
    return folder


async def _clean_up(library, folder):
    await remove_chroma_folder(folder, library.repository, library.db)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "chroma_db"


async def test_the_folder_goes_with_the_text_of_deleted_documents(
    open_library, folder, tmp_path
):
    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        # Left by a version that did not overwrite deleted text.
        with closing(sqlite3.connect(tmp_path / "library.db")) as database, database:
            database.execute("PRAGMA secure_delete=OFF")
            database.execute("CREATE TABLE leftover (text TEXT)")
            database.execute("INSERT INTO leftover VALUES ('SECRET-OLD salaries')")
        with closing(sqlite3.connect(tmp_path / "library.db")) as database, database:
            database.execute("PRAGMA secure_delete=OFF")
            database.execute("DROP TABLE leftover")
        assert b"SECRET-OLD" in (tmp_path / "library.db").read_bytes()

        _chroma_folder(folder, {"doc": ["Zebra lease."], "gone": ["SECRET salaries."]})
        await _clean_up(library, folder)

        assert not folder.exists()
        assert b"SECRET-OLD" not in (tmp_path / "library.db").read_bytes()
        assert await library.find("zebra lease") == ["doc"]
        # Nothing to do at the next start.
        await _clean_up(library, folder)


async def test_an_empty_index_goes(open_library, folder):
    async with open_library() as library:
        await _clean_up(library, _chroma_folder(folder, {}))
    assert not folder.exists()


async def test_files_of_others_in_the_folder_stay(open_library, folder):
    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        _chroma_folder(folder, {"doc": ["Zebra lease."]})
        (folder / "photos").mkdir()
        (folder / "photos" / "cat.jpg").write_bytes(b"cat")
        for suffix in ("-wal", "-shm", "-journal"):
            (folder / f"chroma.sqlite3{suffix}").touch()
        await _clean_up(library, folder)
    assert [path.name for path in folder.iterdir()] == ["photos"]
    assert (folder / "photos" / "cat.jpg").exists()


@pytest.mark.parametrize(
    ("documents", "collections", "said"),
    [
        ({"doc": ["Text sent to /index."]}, ["documents"], "documents doc. This"),
        ({"doc": ["Zebra lease.", "More text."]}, ["documents"], "other text"),
        ({"unknown": ["Zebra lease."]}, ["documents"], "none of its documents"),
        ({"doc": ["Zebra lease."]}, ["documents", "photos"], "does not look like"),
        ({}, ["photos"], "none of its documents"),
    ],
    ids=["other text", "extra text", "other database", "other collection", "other app"],
)
async def test_a_folder_with_something_to_lose_stays(
    open_library, folder, caplog, documents, collections, said
):
    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        _chroma_folder(folder, documents, collections)
        await _clean_up(library, folder)
    assert (folder / "chroma.sqlite3").exists()
    assert (folder / SEGMENT / "data_level0.bin").exists()
    assert said in caplog.text and str(folder) in caplog.text


@pytest.mark.parametrize("own", [{}, {"doc": ["Zebra lease."]}], ids=["none", "some"])
async def test_entries_of_another_app_stay(open_library, folder, caplog, own):
    """Another app may use the same folder and the same collection name."""
    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        _chroma_folder(folder, {**own, "notes": ["Text of another app."]})
        with closing(sqlite3.connect(folder / "chroma.sqlite3")) as store, store:
            store.execute(
                "UPDATE embedding_metadata SET key = 'source' "
                "WHERE key = 'document_id' AND string_value = 'notes'"
            )
        await _clean_up(library, folder)
    assert (folder / "chroma.sqlite3").exists()
    assert "does not look like the index of this application" in caplog.text


@pytest.mark.parametrize("kept_folder", [False, True])
async def test_old_deleted_text_goes_once_whatever_happens_to_the_folder(
    open_library, folder, tmp_path, kept_folder
):
    path = tmp_path / "library.db"

    def leave(text):
        """Delete ``text`` as an older version did, without overwriting it."""
        for statement in (
            f"CREATE TABLE leftover AS SELECT '{text}' AS text",
            "DROP TABLE leftover",
        ):
            with closing(sqlite3.connect(path)) as database, database:
                database.execute("PRAGMA secure_delete=OFF")
                database.execute(statement)
        assert text.encode() in path.read_bytes()

    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        if kept_folder:
            _chroma_folder(folder, {"doc": ["Text sent to /index."]})
        leave("SECRET-OLD")
        await _clean_up(library, folder)
        assert b"SECRET-OLD" not in path.read_bytes()
        assert folder.exists() == kept_folder

        # Rewriting a large file takes long, so later starts leave it alone.
        leave("SECRET-NEW")
        await _clean_up(library, folder)
        assert b"SECRET-NEW" in path.read_bytes()


@pytest.mark.parametrize("problem", ["damaged", "vacuum", "remove"])
async def test_a_failure_is_logged_and_tried_again(
    open_library, folder, monkeypatch, caplog, problem
):
    async with open_library() as library:
        await library.add("doc", "Zebra lease.")
        _chroma_folder(folder, {"doc": ["Zebra lease."]})
        store = folder / "chroma.sqlite3"
        good = store.read_bytes()

        async def full():
            raise OSError("database or disk is full")

        def denied(_path):
            raise PermissionError("denied")

        with monkeypatch.context() as patch:
            if problem == "damaged":
                store.write_bytes(b"not a database" * 100)
            elif problem == "vacuum":
                patch.setattr(library.db, "vacuum", full)
            else:
                patch.setattr(chroma_cleanup.shutil, "rmtree", denied)
            await _clean_up(library, folder)
        assert "The next start tries again" in caplog.text
        assert store.exists()

        store.write_bytes(good)
        await _clean_up(library, folder)
    assert not folder.exists()


def test_the_server_cleans_up_when_it_starts(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.core.config import reload_settings
    from backend.main import create_application

    folder = _chroma_folder(tmp_path / "chroma_db", {})
    for name, value in {
        "DATABASE_URL": f"sqlite+aiosqlite:///{tmp_path / 'app.db'}",
        "VECTOR_STORE_PATH": str(folder),
    }.items():
        monkeypatch.setenv(name, value)
    reload_settings()
    try:
        with TestClient(create_application()) as client:
            assert client.get("/api/health/live").status_code == 200
            assert not folder.exists()
    finally:
        monkeypatch.undo()
        reload_settings()
    shutil.rmtree(folder, ignore_errors=True)
