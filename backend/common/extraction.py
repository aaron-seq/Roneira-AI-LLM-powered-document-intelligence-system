"""Reads uploaded files in processes of their own, a few at a time.

The process has a time limit, and a memory limit where the operating system has one
(Linux, not macOS or Windows). The server goes on answering while a file is read, and
gets back text of a limited length or a reason.

``python -m backend.common.extraction FILE FOLDER`` is that process, and FOLDER is for
its temporary files. It ends when its standard input is closed, so it does not
outlive the server.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any, AsyncIterator, Dict, Tuple

from backend.common import helpers, ocr
from backend.common.helpers import TEXT_EXTENSIONS, TOO_COMPLEX, TextExtractionError
from backend.core.config import get_settings

logger = logging.getLogger(__name__)

#: Files read at the same time, by all users together.
READERS = min(4, max(2, os.cpu_count() or 2))

#: Longest time for one file.
MAX_SECONDS = 600
#: OCR starts no page after this time, so that a slow scan is not lost: the pages
#: that were not reached are listed on the document.
MAX_SECONDS_BEFORE_LAST_PAGE = MAX_SECONDS - 60

#: Memory of the process, and of each tesseract process that it starts.
MAX_MEMORY_BYTES = 1536 * 1024 * 1024

#: A larger text file is read in the process too, because decoding it can keep the
#: server from answering for seconds.
MAX_TEXT_FILE_BYTES = 1024 * 1024

#: What goes from the process to the server's log. A message can quote the file, so
#: its length has a limit as well.
MAX_LOG_LINES = 50
MAX_LINE_CHARS = 4000
MAX_LOG_BYTES = 16 * 1024

_ROOT = str(Path(__file__).resolve().parents[2])

# Not the default pool: search and the database use that one.
_threads = ThreadPoolExecutor(READERS, thread_name_prefix="read-file")


class ReadingQueue:
    """Decides whose file is read next.

    One user may take all places but one, so a user with many scans does not keep
    the others waiting.
    """

    def __init__(self) -> None:
        self._places = asyncio.Semaphore(READERS)
        # Weak, so an entry goes away with its last file.
        self._of_owner: weakref.WeakValueDictionary[str, asyncio.Semaphore] = (
            weakref.WeakValueDictionary()
        )

    @asynccontextmanager
    async def turn(self, owner_id: str) -> AsyncIterator[None]:
        """Wait for a place, and keep it for the length of the block."""
        own = self._of_owner.setdefault(owner_id, asyncio.Semaphore(READERS - 1))
        async with own, self._places:
            yield


def _is_small_text(file_path: str) -> bool:
    extension = os.path.splitext(file_path)[1].lower()
    return (
        extension in TEXT_EXTENSIONS and os.path.getsize(file_path) <= MAX_TEXT_FILE_BYTES
    )


async def extract_text_from_file(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Do ``helpers.extract_text_from_file`` in a process with limits.

    Stops when the file is deleted. A small text file needs no parser and is read
    here.
    """
    if _is_small_text(file_path):
        return await helpers.extract_text_from_file(file_path)

    given_up = threading.Event()
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            _threads, _read_in_process, file_path, given_up
        )
    finally:
        given_up.set()
    if "error" in result:
        raise TextExtractionError(result["error"], metadata=result["metadata"])
    return result["text"], result["metadata"]


def _read_in_process(file_path: str, given_up: threading.Event) -> Dict[str, Any]:
    # Nothing is written to it. The system closes it when the server ends, however
    # that happens.
    process_end, server_end = os.pipe()
    with (
        os.fdopen(process_end, "rb") as stdin,
        os.fdopen(server_end, "wb"),
        # A process that is stopped leaves pictures of pages behind.
        TemporaryDirectory(prefix="roneira-", ignore_cleanup_errors=True) as folder,
    ):
        process = _start(file_path, folder, stdin)
        with process:
            try:
                output = _wait(process, file_path, given_up)
            finally:
                _stop(process)
        notes = b""
        with suppress(FileNotFoundError), open(_log_file(folder), "rb") as log:
            # The last ones, which say why it failed.
            log.seek(max(0, os.path.getsize(log.name) - MAX_LOG_BYTES))
            notes = log.read(MAX_LOG_BYTES)

    if notes:
        logger.warning(
            "While reading %s:\n%s", file_path, notes.decode(errors="replace").strip()
        )
    if process.returncode == 1:
        raise RuntimeError(f"The process that reads files failed on {file_path}")
    if process.returncode:
        # Python ends with 1 at an error. This one was stopped by the system or
        # crashed in a parser, mostly at the memory limit.
        logger.warning("Reading %s ended with code %s", file_path, process.returncode)
        raise TextExtractionError(TOO_COMPLEX)
    return json.loads(output)


def _log_file(folder: str) -> str:
    return os.path.join(folder, "messages.log")


def _start(file_path: str, folder: str, stdin: IO[bytes]) -> "subprocess.Popen[bytes]":
    settings = get_settings()
    with open(_log_file(folder), "wb") as log:
        return subprocess.Popen(  # noqa: S603 - this program, not a shell
            [sys.executable, "-m", __name__, file_path, folder],
            env={
                # One thread per page: with more, a few scans take every core.
                "OMP_THREAD_LIMIT": "1",
                **os.environ,
                "ENABLE_OCR": str(settings.enable_ocr),
                "TESSERACT_PATH": settings.tesseract_path or "",
                "PYTHONPATH": os.pathsep.join(
                    [_ROOT, *filter(None, [os.environ.get("PYTHONPATH")])]
                ),
            },
            stdin=stdin,
            stdout=subprocess.PIPE,
            # Not a pipe: the server would have to keep all of it in memory.
            stderr=log,
            # Its own group, so that tesseract is stopped with it.
            start_new_session=True,
        )


def _wait(
    process: "subprocess.Popen[bytes]", file_path: str, given_up: threading.Event
) -> bytes:
    """Return what the process wrote, unless there is a reason to give up."""
    until = time.monotonic() + MAX_SECONDS
    while True:
        try:
            return process.communicate(timeout=0.5)[0]
        except subprocess.TimeoutExpired:
            if given_up.is_set() or not threading.main_thread().is_alive():
                raise TextExtractionError("The server is stopping.") from None
            if not os.path.exists(file_path):
                raise TextExtractionError("The document was deleted.") from None
            if time.monotonic() > until:
                logger.warning("Gave up on %s after %s seconds", file_path, MAX_SECONDS)
                raise TextExtractionError(TOO_COMPLEX) from None


def _stop(process: "subprocess.Popen[bytes]") -> None:
    """End the process, or a tesseract process that a crash left behind."""
    if process.poll() == 0:
        return
    if os.name == "posix":
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        process.kill()


def _end_with_the_server(folder: str) -> None:
    os.read(sys.stdin.fileno(), 1)
    shutil.rmtree(folder, ignore_errors=True)
    if os.name == "posix" and os.getpgrp() == os.getpid():
        os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)


def _limit_this_process() -> None:
    try:
        import resource
    except ImportError:  # Windows
        return
    # The server answers first when every core is busy.
    os.nice(10)
    # The processor time ends it if the server is no longer there to do so.
    for kind, limit in (
        (resource.RLIMIT_CPU, MAX_SECONDS),
        (resource.RLIMIT_AS, MAX_MEMORY_BYTES),
    ):
        hard = resource.getrlimit(kind)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        try:
            resource.setrlimit(kind, (limit, limit))
        except (OSError, ValueError):  # macOS has no limit on memory
            logger.debug("No limit for %s on this system", kind)


class _ShortFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return super().format(record)[:MAX_LINE_CHARS]


def main(file_path: str, folder: str) -> None:
    """Read one file and write the result to standard output as JSON."""
    _limit_this_process()
    threading.Thread(target=_end_with_the_server, args=(folder,), daemon=True).start()
    tempfile.tempdir = folder
    ocr.deadline = time.monotonic() + MAX_SECONDS_BEFORE_LAST_PAGE

    # Whatever a parser prints goes to the log, not into the result.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    handler = logging.StreamHandler()
    handler.setFormatter(_ShortFormatter())
    lines = itertools.count(1)
    handler.addFilter(lambda _record: next(lines) <= MAX_LOG_LINES)
    logging.basicConfig(level=logging.WARNING, handlers=[handler])
    logging.getLogger("pdfminer").setLevel(logging.ERROR)
    # Pillow warns about images that are within our own limit.
    warnings.simplefilter("ignore")

    result: Dict[str, Any]
    try:
        text, metadata = asyncio.run(helpers.extract_text_from_file(file_path))
        result = {"text": text, "metadata": metadata}
    except TextExtractionError as exc:
        if exc.__cause__:
            logger.warning("%s", exc, exc_info=exc.__cause__)
        result = {"error": str(exc), "metadata": exc.metadata}
    except MemoryError:
        result = {"error": TOO_COMPLEX, "metadata": None}
    with output:
        output.write(json.dumps(result, ensure_ascii=False).encode("utf-8", "replace"))


if __name__ == "__main__":
    main(*sys.argv[1:])
