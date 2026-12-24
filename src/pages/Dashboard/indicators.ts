export interface DashboardIndicators {
    feedback?: { total: number; satisfaction_rate: number | null };
}

/** Rows added to the document list each time. */
export const PAGE_SIZE = 10;

/** The most rows the API returns for one request. */
const MAX_ROWS_PER_REQUEST = 100;

/**
 * The requests that list the first `rowCount` documents.
 *
 * A refresh asks for all of them again, so rows loaded earlier stay and a deleted
 * or finished document cannot leave a gap.
 */
export function listQueries(
    rowCount: number,
    statusFilter: string,
): Array<Record<string, string | number>> {
    const queries = [];
    for (let offset = 0; offset < rowCount; offset += MAX_ROWS_PER_REQUEST) {
        queries.push({
            limit: Math.min(MAX_ROWS_PER_REQUEST, rowCount - offset),
            offset,
            ...(statusFilter === 'all' ? {} : { status_filter: statusFilter }),
        });
    }
    return queries;
}

/** One list from the answers to `listQueries`. A row that moved in between counts once. */
export function mergeListings<T extends { document_id: string }>(
    answers: Array<{ documents?: T[]; total?: number }>,
): { documents: T[]; total: number } {
    const rows = new Map<string, T>();
    for (const row of answers.flatMap((answer) => answer.documents ?? [])) {
        rows.set(row.document_id, row);
    }
    return { documents: [...rows.values()], total: answers.at(-1)?.total ?? 0 };
}

export function filterByName<T extends { document_id: string; filename?: string | null }>(
    documents: T[],
    text: string,
): T[] {
    const wanted = text.trim().toLowerCase();
    return documents.filter((doc) =>
        (doc.filename || doc.document_id).toLowerCase().includes(wanted),
    );
}

/** `matches` is how many of the loaded rows a name filter left, if there is one. */
export function rangeLabel(loaded: number, total: number, matches?: number): string {
    if (total === 0) return '0 documents';
    if (matches === undefined) return `Showing ${loaded} of ${total}`;
    return `${matches} match${matches === 1 ? '' : 'es'} in the first ${loaded} of ${total}`;
}

/** What the server says is wrong with the search index, if it works only in part. */
export function searchIndexNotice(
    components?: Record<string, { status?: string; detail?: string | null }>,
): string | null {
    const index = components?.vector_store;
    if (index?.status !== 'degraded') return null;
    return index.detail || 'The search index is incomplete, so some documents may not be found.';
}

/** What each part that is not working says about itself. A part that is off is not one. */
export function healthProblems(
    components?: Record<string, { status?: string; detail?: string | null }>,
): string[] {
    const problems = Object.values(components ?? {}).flatMap(({ status, detail }) =>
        detail && status !== 'ok' && status !== 'disabled' ? [detail] : [],
    );
    return [...new Set(problems)];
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
            return { label: normalized.toUpperCase(), tone: 'warning' };
        case 'queued':
            return { label: normalized.toUpperCase(), tone: 'info' };
        default:
            return { label: (normalized || 'unknown').toUpperCase(), tone: 'default' };
    }
}
