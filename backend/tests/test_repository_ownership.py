"""A caller has to say whose documents it means."""

import pytest

from backend.repositories.document_repository import ANY_OWNER


@pytest.fixture
def repository(client, app):
    return app.state.container.document_repository


@pytest.mark.parametrize("method", ["get", "list", "get_chunks", "delete", "stats"])
def test_leaving_out_the_owner_is_an_error(repository, method):
    args = [] if method in ("list", "stats") else ["doc"]
    with pytest.raises(TypeError, match="owner_id"):
        getattr(repository, method)(*args)


def test_each_owner_sees_only_their_own(client, repository):
    run = client.portal.call

    async def add(document_id, owner_id):
        await repository.create(
            document_id=document_id,
            owner_id=owner_id,
            filename="a.txt",
            size_bytes=1,
            checksum="0",
        )
        await repository.sync_chunks(
            document_id,
            owner_id,
            [{"chunk_id": f"{document_id}_0", "chunk_index": 0, "content": "Text."}],
            chunk_count=1,
            embeddings_are_real=False,
        )

    run(add, "own-a", "ann")
    run(add, "own-b", "ben")

    def count(method, document_id, owner_id):
        async def call():
            return await getattr(repository, method)(document_id, owner_id=owner_id)

        return run(call)

    assert count("get", "own-a", "ben") is None
    assert count("get_chunks", "own-a", "ben") == []
    assert count("delete", "own-a", "ben") is False
    # No user has this id; it must not mean "everyone".
    assert count("get", "own-a", None) is None

    assert count("get", "own-a", "ann").id == "own-a"
    assert len(count("get_chunks", "own-a", "ann")) == 1
    assert count("get", "own-b", ANY_OWNER).id == "own-b"
    assert len(count("get_chunks", "own-b", ANY_OWNER)) == 1
    assert count("delete", "own-a", "ann") is True
    assert count("delete", "own-b", ANY_OWNER) is True
