"""No file takes the server's memory, time or attention from everybody else."""

from __future__ import annotations

import asyncio
import io
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from backend.common.helpers import TextExtractionError, extract_text_from_file
from backend.core.models import DocumentStatus
from backend.tests.test_document_contents import PAGE, _scan_pdf
from backend.tests.test_text_extraction import (
    SCAN_LINES,
    _render_scan,
    _wait,
    requires_ocr,
)


def _is_running(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except FileNotFoundError:
        return False


def _ends(pid: int, seconds: float = 10) -> bool:
    until = time.monotonic() + seconds
    while _is_running(pid):
        if time.monotonic() > until:
            return False
        time.sleep(0.05)
    return True


@pytest.fixture
def endless_file(tmp_path):
    """An image whose data never comes, so that reading it does not finish."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("this system has no named pipes")
    path = tmp_path / "endless.png"
    os.mkfifo(path)
    keep_open = os.open(path, os.O_RDWR)
    yield str(path)
    os.close(keep_open)


@pytest.fixture
def readers(monkeypatch):
    """The processes that were started to read files."""
    from backend.common import extraction

    started = []
    start = extraction._start

    def record(*args):
        started.append(start(*args))
        return started[-1]

    monkeypatch.setattr(extraction, "_start", record)
    return started


class TestOneFile:
    @pytest.mark.skipif(sys.platform != "linux", reason="the memory limit is Linux only")
    def test_a_word_file_that_needs_too_much_memory_is_refused(
        self, client, auth_headers
    ):
        from docx import Document

        empty = io.BytesIO()
        Document().save(empty)
        file = io.BytesIO()
        with (
            zipfile.ZipFile(empty) as source,
            zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as target,
        ):
            for name in source.namelist():
                data = source.read(name)
                if name == "word/document.xml":
                    before, after = data.split(b"<w:body>")
                    data = before + b"<w:body>" + b"<w:p/>" * 5_500_000 + after
                target.writestr(name, data)

        document_id = client.post(
            "/api/documents/upload",
            headers=auth_headers,
            files={"file": ("notes.docx", file.getvalue())},
        ).json()["document_id"]
        body = _wait(client, auth_headers, document_id, timeout=60)
        assert body["status"] == "failed"
        assert "too large or too complex" in body["error"]

    @pytest.mark.asyncio
    async def test_too_much_text_is_refused_and_not_cut(self, tmp_path):
        from backend.common.helpers import MAX_TEXT_CHARS

        path = tmp_path / "long.txt"
        path.write_text("a" * (MAX_TEXT_CHARS + 1))
        with pytest.raises(TextExtractionError, match="5,000,000 characters"):
            await extract_text_from_file(str(path))

    @requires_ocr
    @pytest.mark.asyncio
    async def test_reading_has_a_time_limit(self, endless_file, readers, monkeypatch):
        from backend.common import extraction

        monkeypatch.setattr(extraction, "MAX_SECONDS", 1)
        with pytest.raises(TextExtractionError, match="too large or too complex"):
            await extraction.extract_text_from_file(endless_file)
        assert readers[0].returncode < 0

    @requires_ocr
    @pytest.mark.asyncio
    async def test_a_scan_keeps_the_pages_that_were_read_in_time(
        self, tmp_path, monkeypatch
    ):
        """OCR stops before the time limit, so the pages until then are not lost."""
        from backend.common import helpers, ocr

        path = _scan_pdf(
            tmp_path / "long.pdf",
            [(_render_scan(SCAN_LINES, PAGE), 1, []) for _ in range(3)],
        )
        read_page = ocr._image_to_text

        def the_last_page_in_time(image):
            text = read_page(image)
            monkeypatch.setattr(ocr, "deadline", time.monotonic())
            return text

        monkeypatch.setattr(ocr, "_image_to_text", the_last_page_in_time)
        text, metadata = await helpers.extract_text_from_file(path)
        assert "INV-2025-1001" in text
        assert metadata["ocr_pages"] == [1]
        assert metadata["ocr_skipped_pages"] == [2, 3]

    @requires_ocr
    @pytest.mark.asyncio
    async def test_deleting_the_file_ends_it(self, endless_file, readers):
        from backend.common import extraction

        reading = asyncio.create_task(extraction.extract_text_from_file(endless_file))
        await asyncio.sleep(1)
        os.remove(endless_file)
        with pytest.raises(TextExtractionError, match="was deleted"):
            await asyncio.wait_for(reading, 5)
        assert readers[0].returncode < 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("program", "error", "message"),
        [
            ("import os; os.abort()", TextExtractionError, "too complex"),
            ("raise SystemExit(1)", RuntimeError, "failed on"),
        ],
        ids=["crash in a parser", "defect of ours"],
    )
    async def test_a_reader_that_dies_is_not_an_empty_document(
        self, tmp_path, monkeypatch, program, error, message
    ):
        from backend.common import extraction

        monkeypatch.setattr(
            extraction,
            "_start",
            lambda *_args: subprocess.Popen(
                [sys.executable, "-c", program],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ),
        )
        file = tmp_path / "file.pdf"
        file.touch()  # a missing one counts as deleted
        with pytest.raises(error, match=message):
            await extraction.extract_text_from_file(str(file))

    @requires_ocr
    def test_the_process_ends_with_the_server_and_leaves_nothing(
        self, tmp_path, endless_file
    ):
        """Even when the server is killed and can do nothing about it."""
        from backend.common import extraction

        folder = tmp_path / "temporary"
        folder.mkdir()
        (folder / "page.png").write_text("a picture of a page")
        end, server_end = os.pipe()
        with os.fdopen(end, "rb") as stdin:
            process = extraction._start(endless_file, str(folder), stdin)
        try:
            time.sleep(1)
            assert process.poll() is None
            os.close(server_end)
            assert process.wait(10) < 0
            assert not folder.exists()
        finally:
            process.kill()
            process.communicate()

    @pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
    def test_only_its_own_child_processes_end_with_it(self):
        """OCR runs in a program of its own, which a crash of the reader leaves.

        Another server on the same machine keeps the programs that it started.
        """
        from backend.common import extraction

        program = (
            "import os, subprocess;"
            "print(subprocess.Popen(['sleep', '60']).pid, flush=True);"
            "os.abort()"
        )
        readers = [
            subprocess.Popen(
                [sys.executable, "-c", program],
                stdout=subprocess.PIPE,
                start_new_session=True,
            )
            for _ in range(2)
        ]
        child, child_of_another = (int(r.stdout.readline()) for r in readers)
        for reader in readers:
            reader.wait()
        assert _is_running(child)

        extraction._stop(readers[0])
        assert _ends(child)
        assert _is_running(child_of_another)

        extraction._stop(readers[1])
        assert _ends(child_of_another)
        for reader in readers:
            reader.stdout.close()


class TestSeveralFiles:
    @pytest.mark.asyncio
    async def test_one_user_leaves_a_place_for_the_others(self):
        from backend.common.extraction import READERS, ReadingQueue

        queue, reading, done = ReadingQueue(), [], asyncio.Event()

        async def read(owner_id: str) -> None:
            async with queue.turn(owner_id):
                reading.append(owner_id)
                await done.wait()

        tasks = [asyncio.create_task(read("ann")) for _ in range(READERS + 2)]
        await asyncio.sleep(0.05)
        assert reading == ["ann"] * (READERS - 1)

        tasks.append(asyncio.create_task(read("ben")))
        await asyncio.sleep(0.05)
        assert reading[-1] == "ben"

        done.set()
        await asyncio.gather(*tasks)
        assert len(reading) == len(tasks)

    @requires_ocr
    @pytest.mark.asyncio
    async def test_a_waiting_document_stays_queued(
        self, open_library, endless_file, monkeypatch
    ):
        from backend.common.extraction import READERS

        monkeypatch.setattr("backend.services.document_processor.SHUTDOWN_SECONDS", 0)
        async with open_library() as library:
            for number in range(READERS):
                await _begin(library, f"scan-{number}", endless_file)
            await asyncio.sleep(0.5)
            states = [
                (await library.repository.get(f"scan-{number}", owner_id="owner")).status
                for number in range(READERS)
            ]
            assert states.count(DocumentStatus.PROCESSING) == READERS - 1
            assert states.count(DocumentStatus.QUEUED) == 1

            # Somebody else's document is not held up.
            await asyncio.wait_for(library.add("note", owner_id="other"), 10)
            note = await library.repository.get("note", owner_id="other")
            assert note.status == DocumentStatus.COMPLETED
            await library.processor.close()


async def _begin(library, document_id: str, path: str) -> None:
    await library.repository.create(
        document_id=document_id,
        owner_id="owner",
        filename="endless.png",
        size_bytes=1,
        checksum="0",
        storage_path=path,
    )
    library.processor.start(
        library.processor.process_document(
            document_id=document_id,
            owner_id="owner",
            file_path=path,
            options={"enhance_with_ai": False},
            filename="endless.png",
        )
    )


@requires_ocr
@pytest.mark.asyncio
async def test_a_stopping_server_does_not_wait_for_a_long_document(
    open_library, endless_file, readers, monkeypatch
):
    monkeypatch.setattr("backend.services.document_processor.SHUTDOWN_SECONDS", 1)
    async with open_library() as library:
        await _begin(library, "scan", endless_file)
        await asyncio.sleep(0.5)
        started = time.monotonic()
        await library.processor.close()
        assert time.monotonic() - started < 3

        assert await asyncio.to_thread(readers[0].wait, 5) < 0
        # The next start tells the user what happened.
        assert await library.processor.fail_interrupted() == 1


@pytest.mark.asyncio
async def test_a_stopping_server_lets_a_short_document_finish(open_library):
    async with open_library() as library:
        library.processor.start(library.add("note"))
        await asyncio.sleep(0)
        await library.processor.close()
        note = await library.repository.get("note", owner_id="owner")
        assert note.status == DocumentStatus.COMPLETED


class TestAnalysis:
    """Time grows with the length of the text, not with its square."""

    @pytest.mark.parametrize("unit", ["a", "a.", "1", "1,", "555 ", "a@"])
    def test_a_long_text_is_analysed_in_seconds(self, unit):
        from backend.services.document_insights import build_insights

        text = unit * (200_000 // len(unit))
        started = time.process_time()
        build_insights(text)
        assert time.process_time() - started < 4

    def test_addresses_and_amounts_are_still_found(self):
        from backend.services.document_insights import extract_entities

        found = extract_entities(
            "Write to billing.team+eu@accounts.example-company.co.uk. The rent is "
            "1,250,000.50 USD, the fee $4.2 million, the deposit 900 euros."
        )
        text = str(found)
        for expected in (
            "billing.team+eu@accounts.example-company.co.uk",
            "1,250,000.50 USD",
            "$4.2 million",
            "900 euros",
        ):
            assert expected in text


class TestUnreadableCharacters:
    def test_they_are_counted_wherever_the_text_is_used(self, client, auth_headers):
        ids = []
        for damage in (b"\xff\xfe", b""):
            response = client.post(
                "/api/documents/upload",
                headers=auth_headers,
                files={"file": ("a.txt", "Müller, Köln, Straße.".encode() + damage)},
            )
            ids.append(response.json()["document_id"])
            body = _wait(client, auth_headers, ids[-1])
            assert body["status"] == "completed"
            assert body["unreadable_characters"] == len(damage)

        damaged, whole = ids
        notice = "2 character(s) could not be read"
        export = "/api/documents/{}/export"
        assert notice in client.get(export.format(damaged), headers=auth_headers).text
        assert notice not in client.get(export.format(whole), headers=auth_headers).text

        both = {"left": damaged, "right": whole}
        comparison = client.get(
            "/api/documents/compare", headers=auth_headers, params=both
        ).json()
        assert comparison["left_unreadable_characters"] == 2
        assert comparison["right_unreadable_characters"] == 0
        assert (
            "2 character(s) of a.txt could not be read"
            in client.get(
                "/api/documents/compare",
                headers=auth_headers,
                params={**both, "fmt": "markdown"},
            ).text
        )

        client.post(
            f"/api/documents/{damaged}/index",
            headers=auth_headers,
            json={"content": "A corrected text."},
        )
        status = client.get(f"/api/documents/{damaged}/status", headers=auth_headers)
        assert status.json()["unreadable_characters"] == 0
