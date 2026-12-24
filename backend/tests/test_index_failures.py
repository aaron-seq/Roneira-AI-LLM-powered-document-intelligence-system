"""What the user and the operator are told when a document cannot be indexed."""

from types import SimpleNamespace

import pytest

from backend.repositories.document_repository import ANY_OWNER
from backend.services import document_processor
from backend.utils.exceptions import ProcessingError


class TestFailedReindex:
    @pytest.mark.parametrize("broken", ["embedding", "saving"])
    async def test_the_old_text_stays_searchable(self, open_library, monkeypatch, broken):
        async with open_library(model="some-model") as library:
            await library.add(text="Zebra lease terms.")
            before = await library.repository.get("doc", owner_id="owner")

            async def fail(*_args, **_kwargs):
                raise RuntimeError("cannot write /srv/data/app.db")

            with monkeypatch.context() as patch:
                if broken == "embedding":
                    patch.setattr(
                        library.retrieval.embedding_service, "embed_texts", fail
                    )
                    patch.setattr(library.index, "embed", fail)
                else:
                    patch.setattr(library.repository, "save_index", fail)
                result = await library.processor.reindex_document(
                    "doc", "owner", content="Walrus holiday.", metadata={"tag": "new"}
                )
            assert result == {
                "document_id": "doc",
                "chunks_indexed": 0,
                "success": False,
                "error": "The document could not be indexed.",
            }

            after = await library.repository.get("doc", owner_id="owner")
            assert after.to_status_dict(include_text=True) == before.to_status_dict(
                include_text=True
            )
            assert after.status.value == "completed"
            assert await library.find("zebra lease") == ["doc"]
            assert await library.find("walrus holiday", min_score=0.1) == []

            again = await library.processor.reindex_document(
                "doc", "owner", content="Walrus holiday."
            )
            assert again["success"]
            assert await library.find("walrus holiday") == ["doc"]
            assert await library.find("zebra lease", min_score=0.1) == []

    async def test_a_document_deleted_meanwhile_does_not_come_back(
        self, open_library, monkeypatch
    ):
        async with open_library() as library:
            await library.add()
            prepare = library.retrieval.prepare_index

            async def deleted_first(*args, **kwargs):
                await library.repository.delete("doc", owner_id="owner")
                return await prepare(*args, **kwargs)

            monkeypatch.setattr(library.retrieval, "prepare_index", deleted_first)
            assert await library.processor.reindex_document("doc", "owner") is None
            assert (await library.index.get_stats())["document_count"] == 0


async def test_a_failed_save_does_not_tell_the_user_why(open_library, monkeypatch):
    async with open_library() as library:

        async def fail(*_args, **_kwargs):
            raise RuntimeError("cannot write /srv/data/app.db")

        monkeypatch.setattr(library.repository, "save_index", fail)
        await library.add()
        document = await library.repository.get("doc", owner_id=ANY_OWNER)
        assert document.status.value == "failed"
        assert "server error" in document.error
        assert "/srv" not in document.error
        assert (await library.index.get_stats())["document_count"] == 0


class TestDeletingTheOriginalFile:
    async def test_the_document_stays_until_its_file_is_gone(
        self, open_library, monkeypatch, tmp_path
    ):
        async with open_library() as library:
            source = await library.add()

            def denied(path):
                raise PermissionError(13, "Permission denied", path)

            with monkeypatch.context() as patch:
                patch.setattr(document_processor.os, "remove", denied)
                with pytest.raises(ProcessingError) as excinfo:
                    await library.processor.delete_document("doc", "owner")
            assert str(tmp_path) not in str(excinfo.value)
            assert source.exists()

            # Nothing was removed, so nothing about the document has changed.
            kept = await library.repository.get("doc", owner_id=ANY_OWNER)
            assert kept.status.value == "completed"
            assert kept.error is None
            assert await library.find("zebra lease") == ["doc"]

            assert await library.processor.delete_document("doc", "owner") is True
            assert not source.exists()
            assert await library.repository.get("doc", owner_id=ANY_OWNER) is None

    async def test_a_file_that_is_already_gone_is_fine(self, open_library):
        async with open_library() as library:
            (await library.add()).unlink()
            assert await library.processor.delete_document("doc", "owner") is True


class TestModelAnalysisOfTheWrongShape:
    @pytest.mark.parametrize(
        "summary", [["A", "list"], {"text": "a dict"}, 7, True, None, "  "]
    )
    async def test_a_summary_that_is_not_text_counts_as_missing(
        self, open_library, summary
    ):
        async with open_library() as library:
            analysis = await self._enrich(library.processor, {"summary": summary})
            assert analysis["summary_source"] in ("extractive", "verbatim")
            assert "zebra" in analysis["summary"]

    async def test_other_fields_of_the_wrong_type_are_dropped(self, open_library):
        async with open_library() as library:
            analysis = await self._enrich(
                library.processor,
                {
                    "summary": "A lease.",
                    "key_points": "not a list",
                    "action_items": ["Renew", {"a": 1}, None, "Pay"],
                    "confidence": float("nan"),
                    "document_type": ["lease"],
                    "sentiment": None,
                },
            )
            assert analysis["summary"] == "A lease."
            assert analysis["summary_source"] == "llm"
            assert analysis["key_points"] == []
            assert analysis["action_items"] == ["Renew", "Pay"]
            assert analysis["confidence"] is None
            assert "document_type" not in analysis
            assert "sentiment" not in analysis

    @staticmethod
    async def _enrich(processor, answer):
        async def enhance(_text, _metadata):
            return {"enrichment": "completed", "enhanced_text": "x", **answer}

        processor.llm_service = SimpleNamespace(
            is_available=True, is_initialized=True, enhance_document_data=enhance
        )
        return await processor._enrich("The zebra lease ends in March.", {}, {})


class TestSourcesMatchThePrompt:
    async def test_the_model_reads_as_many_passages_as_were_asked_for(self, open_library):
        """#61: eight were promised, but five or six fitted."""
        async with open_library() as library:
            clauses = [
                f"Clause {i} of the zebra lease covers rent item {i}. " + "Detail. " * 115
                for i in range(12)
            ]
            await library.add("z" * 200, "\n\n".join(clauses))
            found = await library.retrieval.retrieve(
                "zebra lease rent", top_k=8, owner_id="owner"
            )

        assert len(found.context_results) == 8
        assert all(hit.content in found.combined_context for hit in found.results)

    async def test_only_passages_in_the_context_count_as_sources(self, open_library):
        async with open_library() as library:
            clauses = [
                f"Clause {i} of the zebra lease covers rent item {i}. " + "Detail. " * 90
                for i in range(12)
            ]
            await library.add(text="\n\n".join(clauses))
            found = await library.retrieval.retrieve(
                "zebra lease rent", top_k=8, owner_id="owner", max_context_length=4000
            )

        in_context = found.combined_context.count("[Source ")
        assert 0 < in_context < 8
        assert found.context_results == found.results[:in_context]
        # Search shows every match; only an answer is limited by the prompt.
        assert len(found.results) == 8
