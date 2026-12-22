export interface DashboardIndicators {
    feedback?: { total: number; satisfaction_rate: number | null };
}

/** Rows per page of the document list. */
export const PAGE_SIZE = 10;

export function listQuery(page: number, statusFilter: string): Record<string, string | number> {
    return {
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
        ...(statusFilter === 'all' ? {} : { status_filter: statusFilter }),
    };
}

/** The page to show instead of one that emptied out: a delete, or a status that moved on. */
export function lastPageIfEmptied(page: number, rows: number, total: number): number | null {
    return rows === 0 && total > 0 && page > 0 ? Math.ceil(total / PAGE_SIZE) - 1 : null;
}

export function rangeLabel(page: number, rows: number, total: number): string {
    if (total === 0) return '0 documents';
    const start = page * PAGE_SIZE;
    return `Showing ${start + 1}–${Math.min(total, start + rows)} of ${total}`;
}

export function formatFeedback(metrics?: DashboardIndicators | null): string {
    const feedback = metrics?.feedback;
    if (!feedback) return 'Unavailable';
    if (feedback.total === 0 || feedback.satisfaction_rate == null) return 'Not rated';
    return `${(feedback.satisfaction_rate * 100).toFixed(1)}%`;
}

export function describeHealth(status?: string): string {
    switch (status) {
        case 'healthy':
            return 'Services available';
        case 'starting':
            return 'Models loading';
        case 'degraded':
            return 'Reduced capabilities';
        case 'unhealthy':
            return 'Service unavailable';
        default:
            return 'Health unavailable';
    }
}

export function formatFileSize(bytes?: number | null): string {
    if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '0 B';
    if (bytes < 1024) return `${Math.round(bytes)} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export interface DocumentStatusMeta {
    label: string;
    tone: 'success' | 'warning' | 'error' | 'info' | 'default';
}

export function getStatusMeta(status?: string | null): DocumentStatusMeta {
    const normalized = String(status ?? '').toLowerCase();
    switch (normalized) {
        case 'completed':
            return { label: 'COMPLETED', tone: 'success' };
        case 'failed':
            return { label: 'FAILED', tone: 'error' };
        case 'processing':
        case 'analyzing':
        case 'enhancing':
            return { label: normalized.toUpperCase(), tone: 'warning' };
        case 'queued':
        case 'pending':
            return { label: normalized.toUpperCase(), tone: 'info' };
        default:
            return { label: (normalized || 'unknown').toUpperCase(), tone: 'default' };
    }
}
