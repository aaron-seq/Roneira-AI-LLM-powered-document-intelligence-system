"""Root, health, readiness, metrics, feedback and dashboard endpoints."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, Field

from backend.api.dependencies import (
    get_db_manager,
    get_document_processor,
    get_feedback_repository,
    get_retrieval_service,
    get_websocket_manager,
)
from backend.api.security import CurrentUser, get_current_user
from backend.api.strict_route import StrictRoute
from backend.common.ocr import ocr_availability
from backend.core.config import get_settings
from backend.core.database import DatabaseManager
from backend.models.responses import ComponentHealth, HealthCheckResponse
from backend.repositories.feedback_repository import FeedbackRepository
from backend.services.document_processor import DocumentProcessorService
from backend.services.retrieval_service import RetrievalService
from backend.services.websocket_manager import WebSocketManager

logger = logging.getLogger(__name__)
router = APIRouter(route_class=StrictRoute)


class FeedbackRequest(BaseModel):
    """A thumbs up/down on an assistant answer."""

    message_id: str = Field(..., min_length=1, max_length=128)
    is_positive: bool
    session_id: Optional[str] = Field(default=None, max_length=128)
    comment: Optional[str] = Field(default=None, max_length=2000)


class DashboardMetricsResponse(BaseModel):
    """Aggregate figures for the dashboard.

    Every field is measured. A confidence nothing was measured for is null.
    """

    total_documents: int
    documents_by_status: Dict[str, int] = Field(default_factory=dict)
    indexed_chunks: int = 0
    total_words: int = 0
    avg_confidence: Optional[float] = Field(
        default=None, description="Mean AI confidence, or null when unmeasured"
    )
    feedback: Dict[str, Any] = Field(default_factory=dict)
    embeddings_are_real: bool = False
    ai_enrichment_available: bool = False


@router.get("/", tags=["Root"], summary="Service banner")
async def root() -> Dict[str, Any]:
    """Identify the service and point at its documentation."""
    settings = get_settings()
    return {
        "name": settings.app_name,
        "version": settings.version,
        "environment": settings.environment,
        "status": "operational",
        "docs": "/api/docs" if settings.docs_enabled else None,
        "health": "/api/health",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["System"],
    summary="Component-level health",
)
async def health_check(
    db_manager: DatabaseManager = Depends(get_db_manager),
    retrieval: RetrievalService = Depends(get_retrieval_service),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> HealthCheckResponse:
    """Report the health of each dependency.

    Distinguishes *unhealthy* (cannot serve requests) from *degraded* (serving
    with reduced capability). A monitor that only sees "healthy" cannot tell
    that every search result is meaningless because no embedding model loaded.
    """
    settings = get_settings()
    components: Dict[str, ComponentHealth] = {}

    db_ok = await db_manager.health_check()
    components["database"] = ComponentHealth(
        status="ok" if db_ok else "unavailable",
        detail=None if db_ok else "Database connection failed",
    )

    if retrieval.embeddings_are_real:
        components["embeddings"] = ComponentHealth(status="ok")
    elif retrieval.models_loading:
        # Distinct from degraded: this resolves on its own, and searches
        # arriving now wait for it rather than returning worse answers.
        components["embeddings"] = ComponentHealth(
            status="starting",
            detail="Loading the embedding model; searches will wait for it.",
        )
    else:
        components["embeddings"] = ComponentHealth(
            status="degraded",
            detail=(
                "Keyword-only matching: "
                + (retrieval.embedding_service.degraded_reason or "no model loaded")
            ),
        )

    reranker = retrieval.reranker
    if not reranker.is_enabled:
        components["reranking"] = ComponentHealth(
            status="disabled", detail="Switched off (RERANK_RESULTS=false)"
        )
    elif reranker.degraded_reason:
        components["reranking"] = ComponentHealth(
            status="degraded",
            detail=f"Passages are not re-ranked: {reranker.degraded_reason}",
        )
    else:
        components["reranking"] = ComponentHealth(
            status="ok" if reranker.is_available else "starting"
        )

    if db_ok:
        index = await retrieval.vector_index.get_stats()
        waiting = index["documents_waiting"]
        if waiting:
            reason = (
                "preparing them failed. It is tried again automatically; the server "
                "log has the reason"
                if retrieval.embed_missing_failed
                else "they are still being prepared"
            )
            components["vector_store"] = ComponentHealth(
                status="degraded",
                detail=f"Search cannot find {waiting} document(s) yet, because {reason}.",
            )
        else:
            components["vector_store"] = ComponentHealth(
                status="ok",
                detail=f"backend={index['backend']}, chunks={index['document_count']}",
            )
    else:
        components["vector_store"] = ComponentHealth(
            status="unavailable",
            detail="The search index is kept in the database, which is unavailable",
        )

    # In a thread: the first call starts the tesseract program.
    ocr_works, ocr_detail = await asyncio.to_thread(ocr_availability)
    if not settings.enable_ocr:
        ocr_status = "disabled"
    elif ocr_works:
        ocr_status = "ok"
    else:
        ocr_status = "degraded"
        ocr_detail = f"Scans and images cannot be read: {ocr_detail}"
    components["ocr"] = ComponentHealth(status=ocr_status, detail=ocr_detail)

    # Asks Ollama now, unless it was asked a few seconds ago.
    if await processor.llm_service.check_recovery():
        components["llm"] = ComponentHealth(
            status="ok",
            detail=f"Ollama reachable (model: {settings.ollama_model})",
        )
    else:
        components["llm"] = ComponentHealth(
            # Like a search model that is still loading, a download ends by itself.
            status="starting" if processor.llm_service.is_downloading else "degraded",
            detail=(
                f"{processor.llm_service.degraded_reason}. Documents can be searched, "
                "but answers and generated summaries are unavailable."
            ),
        )

    statuses = {component.status for component in components.values()}
    if "unavailable" in statuses:
        overall = "unhealthy"
    elif "starting" in statuses:
        # Not degraded — nothing is missing, it is not all here yet. Reporting
        # "degraded" during every boot would train operators to ignore it.
        overall = "starting"
    elif "degraded" in statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    return HealthCheckResponse(
        status=overall,
        version=settings.version,
        environment=settings.environment,
        components=components,
    )


@router.get("/health/live", tags=["System"], summary="Liveness probe")
async def liveness() -> Dict[str, str]:
    """Always 200 while the process is running.

    Kubernetes restarts a container that fails liveness, so this must not
    depend on the database — a transient DB outage should not trigger a
    restart loop.
    """
    return {"status": "alive"}


@router.get("/health/ready", tags=["System"], summary="Readiness probe")
async def readiness(
    db_manager: DatabaseManager = Depends(get_db_manager),
    retrieval: RetrievalService = Depends(get_retrieval_service),
) -> Dict[str, Any]:
    """Report whether this instance should receive traffic.

    Unlike liveness, this *does* gate on the embedding model. The model loads
    in the background so the process can start answering immediately, and
    until it finishes a search would block waiting for it — which is a slow
    request, not a failed one, but not something to send traffic into when
    another replica is ready. Failing readiness while passing liveness is
    exactly the state the two probes exist to distinguish.
    """
    if not await db_manager.health_check():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    if retrieval.models_loading:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Loading the embedding model",
        )
    return {"status": "ready"}


@router.get(
    "/metrics", tags=["System"], summary="Prometheus metrics", include_in_schema=False
)
async def prometheus_metrics(
    processor: DocumentProcessorService = Depends(get_document_processor),
    websocket_manager: WebSocketManager = Depends(get_websocket_manager),
) -> Response:
    """Expose the Prometheus registry.

    The metrics module and a Grafana dashboard both existed already, but
    nothing served the scrape endpoint, so no metric ever left the process.
    """
    settings = get_settings()
    if not settings.metrics_enabled:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Metrics are disabled"
        )

    from backend.observability.metrics import get_metrics

    metrics = get_metrics()
    # Read when asked, so they always agree with /api/health and the manager.
    metrics.set_provider_health(
        "ollama", healthy=await processor.llm_service.check_recovery()
    )
    metrics.set_active_connections("websocket", websocket_manager.active_connection_count)
    return Response(content=metrics.get_metrics(), media_type=metrics.get_content_type())


@router.post("/feedback", tags=["Feedback"], summary="Rate an answer")
async def submit_feedback(
    request: FeedbackRequest,
    user: CurrentUser = Depends(get_current_user),
    feedback: FeedbackRepository = Depends(get_feedback_repository),
) -> Dict[str, Any]:
    """Record a thumbs up/down against an assistant message."""
    return await feedback.add(
        message_id=request.message_id,
        is_positive=request.is_positive,
        session_id=request.session_id,
        owner_id=user.user_id,
        comment=request.comment,
    )


@router.get(
    "/dashboard/metrics",
    response_model=DashboardMetricsResponse,
    tags=["Dashboard"],
    summary="Aggregate figures for the caller",
)
async def get_dashboard_metrics(
    user: CurrentUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
    feedback: FeedbackRepository = Depends(get_feedback_repository),
    retrieval: RetrievalService = Depends(get_retrieval_service),
) -> DashboardMetricsResponse:
    """Return document and quality statistics for the signed-in user."""
    stats = await processor.stats(owner_id=user.user_id)
    feedback_stats = await feedback.stats(owner_id=user.user_id)
    avg_confidence = await _mean_confidence(processor, user.user_id)

    return DashboardMetricsResponse(
        total_documents=stats["total_documents"],
        documents_by_status=stats["by_status"],
        indexed_chunks=stats["total_chunks"],
        total_words=stats["total_words"],
        avg_confidence=avg_confidence,
        feedback=feedback_stats,
        embeddings_are_real=retrieval.embeddings_are_real,
        ai_enrichment_available=processor.ai_enabled,
    )


async def _mean_confidence(
    processor: DocumentProcessorService, owner_id: str
) -> Optional[float]:
    """Mean AI confidence across completed documents, or None if unmeasured."""
    documents, _ = await processor.list_documents(
        limit=500, status_filter="completed", owner_id=owner_id
    )
    scores = []
    for document in documents:
        confidence = (document.get("ai_insights") or {}).get("confidence")
        if isinstance(confidence, (int, float)):
            scores.append(float(confidence))

    return round(sum(scores) / len(scores), 4) if scores else None
