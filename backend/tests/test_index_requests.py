"""What a request to index a document again accepts."""

import pytest


class TestLateLanguageModel:
    @pytest.mark.asyncio
    async def test_an_upload_notices_a_model_that_started_late(self):
        from types import SimpleNamespace

        from backend.services.document_processor import DocumentProcessorService

        class Late:
            is_initialized = is_available = False

            async def check_recovery(self):
                self.is_initialized = self.is_available = True

            async def enhance_document_data(self, _text, _metadata):
                return {"enrichment": "completed", "summary": "Written by the model."}

        processor = DocumentProcessorService(SimpleNamespace(), SimpleNamespace(), Late())
        analysis = await processor._enrich("The zebra lease.", {}, {})
        assert analysis["summary"] == "Written by the model."
