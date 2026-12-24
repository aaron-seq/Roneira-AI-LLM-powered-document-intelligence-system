"""Document upload, status, retrieval and deletion endpoints.

Every route is scoped to the authenticated caller: a document is only visible
to its owner. Before ownership existed, ``GET /api/documents`` returned every
document uploaded by anyone.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.security.utils import get_authorization_scheme_param

from backend.api.dependencies import (
    get_auth_service,
    get_chat_service,
    get_document_processor,
    get_websocket_manager,
)
from backend.api.security import CurrentUser, get_current_user
from backend.api.strict_route import StrictRoute
from backend.common.ocr import ocr_is_available
from backend.core.config import get_settings
from backend.core.models import DocumentStatus
from backend.models.responses import (
    DocumentChange,
    DocumentComparisonResponse,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from backend.services.auth_service import AuthService
from backend.services.chat_service import ChatService
from backend.services.document_comparison import compare_documents, comparison_thread
from backend.services.document_export import (
    render_comparison_markdown,
    render_markdown,
)
from backend.services.document_processor import DocumentProcessorService
from backend.services.file_validation import (
    ALLOWED_EXTENSIONS,
    FileValidationError,
)
from backend.services.websocket_manager import WebSocketManager

logger = logging.getLogger(__name__)
router = APIRouter(route_class=StrictRoute)

#: How long a connection without an ``Authorization`` header has to sign in.
WEBSOCKET_AUTH_SECONDS = 10.0

#: Longest WebSocket message read, in characters. Room for a token and no more.
MAX_WEBSOCKET_MESSAGE = 8192


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for processing",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file to process"),
    enhance_with_ai: bool = Form(default=True),
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
    websocket_manager: WebSocketManager = Depends(get_websocket_manager),
) -> DocumentUploadResponse:
    """Accept a document, store it, and queue it for processing.

    Returns 202 with a ``document_id``; poll ``/{document_id}/status`` or
    subscribe over the websocket for progress.
    """
    options: Dict[str, Any] = {
        "enhance_with_ai": enhance_with_ai,
    }

    try:
        document_id, stored = await processor.accept_upload(
            file=file, owner_id=user.user_id, processing_options=options
        )
    except FileValidationError as exc:
        # Validation messages are written for the user and safe to return.
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        logger.exception("Upload failed for user %s", user.user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document upload failed. Please try again.",
        ) from exc

    processor.start(
        _process_document_task(
            processor,
            websocket_manager,
            document_id,
            user.user_id,
            stored.path,
            options,
            os.path.basename(file.filename),
        )
    )

    return DocumentUploadResponse(
        document_id=document_id,
        status=DocumentStatus.QUEUED,
        message="Document accepted and queued for processing",
        filename=os.path.basename(file.filename),
        size_bytes=stored.size_bytes,
        checksum=stored.checksum,
        detected_type=stored.detected_type,
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List your documents",
)
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=1_000_000),
    status_filter: Optional[str] = Query(
        default=None,
        description="Filter by status: queued, processing, completed, failed",
    ),
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> DocumentListResponse:
    """Return a page of the caller's documents, newest first."""
    try:
        documents, total = await processor.list_documents(
            limit=limit,
            offset=offset,
            status_filter=status_filter,
            owner_id=user.user_id,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    return DocumentListResponse(
        documents=[DocumentStatusResponse.model_validate(d) for d in documents],
        total=total,
        limit=limit,
        offset=offset,
        has_more=offset + len(documents) < total,
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get processing status",
)
async def get_document_status(
    document_id: str,
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> DocumentStatusResponse:
    """Return the current processing state of one document."""
    status_data = await processor.get_document_status(document_id, owner_id=user.user_id)
    if not status_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return DocumentStatusResponse(**status_data)


@router.get(
    "/compare",
    response_model=DocumentComparisonResponse,
    summary="Compare two documents paragraph by paragraph",
)
async def compare(
    left: str = Query(description="Document ID of the baseline document"),
    right: str = Query(description="Document ID of the document to compare against"),
    fmt: str = Query(
        default="json",
        pattern="^(json|markdown)$",
        description="'markdown' returns a downloadable report instead of JSON",
    ),
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
):
    """Report what changed between two of the caller's documents.

    The answer is computed from the stored text of both documents, so it does
    not depend on the LLM and cannot invent a change that is not there.

    Declared above ``/{document_id}`` deliberately: FastAPI matches routes in
    order, so a literal path registered later would be swallowed by the
    parameterised one and "compare" would be looked up as a document ID.
    """
    documents = {}
    for side, document_id in (("left", left), ("right", right)):
        # Ownership is enforced by passing owner_id, so one caller cannot
        # diff another tenant's document — or learn that it exists.
        document = await processor.repository.get(document_id, owner_id=user.user_id)
        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One of the documents to compare was not found.",
            )
        if not (document.extracted_text or "").strip():
            status_value = (
                document.status.value
                if hasattr(document.status, "value")
                else str(document.status)
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"{document.filename} has no extracted text to compare. "
                    f"Its status is '{status_value}'."
                ),
            )
        documents[side] = document

    result = await asyncio.get_running_loop().run_in_executor(
        comparison_thread,
        compare_documents,
        documents["left"].extracted_text,
        documents["right"].extracted_text,
    )
    result["left_filename"] = documents["left"].filename
    result["right_filename"] = documents["right"].filename
    for side, document in documents.items():
        reading = document.to_status_dict()
        result[f"{side}_unread_pages"] = reading["ocr_skipped_pages"]
        result[f"{side}_unreadable_characters"] = reading["unreadable_characters"]

    if fmt == "markdown":
        return PlainTextResponse(
            render_comparison_markdown(result),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="comparison.md"'},
        )

    return DocumentComparisonResponse(
        left_document_id=left,
        right_document_id=right,
        left_filename=documents["left"].filename,
        right_filename=documents["right"].filename,
        changes=[DocumentChange(**change) for change in result["changes"]],
        added=result["added"],
        removed=result["removed"],
        changed=result["changed"],
        unchanged_paragraphs=result["unchanged_paragraphs"],
        left_paragraphs=result["left_paragraphs"],
        right_paragraphs=result["right_paragraphs"],
        similarity=result["similarity"],
        left_unread_pages=result["left_unread_pages"],
        right_unread_pages=result["right_unread_pages"],
        left_unreadable_characters=result["left_unreadable_characters"],
        right_unreadable_characters=result["right_unreadable_characters"],
        truncated=result["truncated"],
    )


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get a document with its extracted text and analysis",
)
async def get_document(
    document_id: str,
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> DocumentDetailResponse:
    """Return the full processing result for one document."""
    document = await processor.get_document(document_id, owner_id=user.user_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return DocumentDetailResponse(**document)


@router.get(
    "/{document_id}/export",
    summary="Export a document's analysis as Markdown",
    response_class=PlainTextResponse,
)
async def export_document(
    document_id: str,
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> PlainTextResponse:
    """Return the summary, extracted details and text as a Markdown file.

    Possible personal data is listed as counts, but nothing is redacted: the
    export includes the document's own text.
    """
    document = await processor.get_document(document_id, owner_id=user.user_id)
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )

    filename = os.path.basename(document.get("filename") or document_id) + ".md"
    # A header holds plain text only, so the real name is sent percent-encoded.
    plain_name = "".join(
        c if c.isascii() and c.isprintable() and c not in '"\\' else "_" for c in filename
    )
    return PlainTextResponse(
        render_markdown(document),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{plain_name}"; '
                f"filename*=utf-8''{quote(filename, safe='')}"
            ),
        },
    )


@router.get(
    "/{document_id}/source",
    summary="Download the original uploaded file",
    response_class=FileResponse,
)
async def download_source(
    document_id: str,
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
):
    """Return the original file so a citation can be verified against it.

    Serving this through an authorized route (rather than a public static
    mount) is what keeps one tenant's documents out of another's reach.
    """
    document = await processor.repository.get(document_id, owner_id=user.user_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    if not document.storage_path or not os.path.exists(document.storage_path):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail=(
                "The source file is no longer retained for this document. "
                "Source retention is controlled by RETAIN_SOURCE_FILES and "
                "SOURCE_RETENTION_DAYS."
            ),
        )

    return FileResponse(
        path=document.storage_path,
        filename=document.filename,
        media_type=document.content_type or "application/octet-stream",
        # Never render an uploaded document inline in the browser: an HTML or
        # SVG payload served same-origin would run as our own page.
        content_disposition_type="attachment",
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its index entries",
)
async def delete_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
    chat_service: ChatService = Depends(get_chat_service),
) -> DocumentDeleteResponse:
    """Remove a document, its chunks, its vectors, and its stored file."""
    deleted = await processor.delete_document(document_id, owner_id=user.user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    # Afterwards, because it waits for an answer that is still being written.
    background_tasks.add_task(chat_service.forget_document, document_id, user.user_id)
    return DocumentDeleteResponse(document_id=document_id, deleted=True)


@router.get("/formats/supported", summary="List accepted upload formats")
async def supported_formats() -> Dict[str, Any]:
    """Report what the server will accept, so clients need not guess."""
    from backend.core.config import get_settings

    settings = get_settings()
    ocr_avail = await asyncio.to_thread(ocr_is_available)
    ocr_reason: Optional[str] = None
    if not ocr_avail:
        ocr_reason = (
            "OCR is disabled (ENABLE_OCR=false)."
            if not settings.enable_ocr
            else "OCR is unavailable on the server."
        )
    return {
        "extensions": sorted(ALLOWED_EXTENSIONS),
        "max_file_size_bytes": settings.max_file_size,
        "max_file_size_mb": settings.max_file_size // (1024 * 1024),
        "ocr_available": ocr_avail,
        "ocr_reason": ocr_reason,
    }


@router.websocket("/ws/{client_id}")
async def websocket_document_updates(
    websocket: WebSocket,
    auth_service: AuthService = Depends(get_auth_service),
    processor: DocumentProcessorService = Depends(get_document_processor),
    websocket_manager: WebSocketManager = Depends(get_websocket_manager),
):
    """Stream the caller's own documents' processing progress.

    Sign in with an ``Authorization: Bearer`` header or, where the client cannot
    set one (browsers), with ``{"type": "auth", "token": "..."}`` as the first
    message. Then send ``{"type": "subscribe", "document_id": "..."}``.

    ``client_id`` stays in the path for existing clients and has no effect: the
    server gives every connection its own id.
    """
    address = websocket.client.host if websocket.client else "unknown"
    with websocket_manager.admit(address) as admitted:
        if not admitted:
            raise WebSocketException(
                status.WS_1013_TRY_AGAIN_LATER, "Too many connections"
            )
        signed_in = await _accept_signed_in(websocket, auth_service)
        if signed_in is None:
            return
        user, seconds_left = signed_in

        async def find_document(document_id: str) -> Optional[Dict[str, Any]]:
            return await processor.get_document_status(document_id, owner_id=user.user_id)

        connection_id = await websocket_manager.connect(websocket, find_document)
        try:
            async with asyncio.timeout(seconds_left):
                while True:
                    message = await _receive_text(websocket)
                    await websocket_manager.handle_client_message(connection_id, message)
        except TimeoutError as exc:
            raise WebSocketException(
                status.WS_1008_POLICY_VIOLATION, "The sign-in has expired"
            ) from exc
        except WebSocketDisconnect:
            pass
        finally:
            await websocket_manager.disconnect(connection_id)


async def _accept_signed_in(
    websocket: WebSocket, auth_service: AuthService
) -> Optional[Tuple[CurrentUser, Optional[float]]]:
    """Accept a connection and identify its user, by the HTTP routes' rules.

    Returns the user and the seconds until their token expires, or ``None`` when
    the client left first.

    Raises:
        WebSocketException: closes the connection with 1008 (policy violation).
    """
    settings = get_settings()
    # CORS does not cover WebSockets, so the browser's Origin is checked here.
    origin = websocket.headers.get("origin")
    if origin and not {origin, "*"} & set(settings.allowed_origins):
        raise WebSocketException(status.WS_1008_POLICY_VIOLATION, "Origin not allowed")

    await websocket.accept()
    scheme, token = get_authorization_scheme_param(websocket.headers.get("authorization"))
    if scheme.lower() != "bearer":
        token = ""
    try:
        if not token and settings.require_authentication:
            token = await _token_from_first_message(websocket)
        user = await get_current_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=token),
            auth_service,
        )
        claims = auth_service.verify_token(token) if token else None
        return user, claims["exp"] - time.time() if claims else None
    except HTTPException as exc:
        raise WebSocketException(
            status.WS_1008_POLICY_VIOLATION, "Not authenticated"
        ) from exc
    except WebSocketDisconnect:
        return None


async def _token_from_first_message(websocket: WebSocket) -> str:
    """The token in a first ``auth`` message, or "" when there is none in time."""
    try:
        message = json.loads(
            await asyncio.wait_for(_receive_text(websocket), WEBSOCKET_AUTH_SECONDS)
        )
    except (asyncio.TimeoutError, ValueError, RecursionError):
        return ""
    if not isinstance(message, dict) or message.get("type") != "auth":
        return ""
    token = message.get("token")
    return token if isinstance(token, str) else ""


async def _receive_text(websocket: WebSocket) -> str:
    """The next text message, closing the connection on anything else."""
    try:
        message = await websocket.receive_text()
    except KeyError:
        message = None
    if message is None:
        raise WebSocketException(status.WS_1003_UNSUPPORTED_DATA, "Text messages only")
    if len(message) > MAX_WEBSOCKET_MESSAGE:
        raise WebSocketException(status.WS_1009_MESSAGE_TOO_BIG, "Message too long")
    return message


async def _process_document_task(
    processor: DocumentProcessorService,
    ws_manager: WebSocketManager,
    document_id: str,
    owner_id: str,
    file_path: str,
    options: Dict[str, Any],
    filename: str,
) -> None:
    """Background entry point for the processing pipeline."""

    async def progress(update: Dict[str, Any]) -> None:
        # broadcast_progress takes a percentage and a stage label, not the
        # whole status dict; passing the dict put an object where clients
        # expect a number.
        await ws_manager.broadcast_progress(
            document_id,
            progress=int(update.get("progress", 0)),
            stage=update.get("message"),
        )
        if update.get("status") in ("completed", "failed"):
            await ws_manager.broadcast_status(document_id, update["status"], data=update)

    await processor.process_document(
        document_id=document_id,
        owner_id=owner_id,
        file_path=file_path,
        options=options,
        filename=filename,
        progress_callback=progress,
    )
