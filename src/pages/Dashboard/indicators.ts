export interface DashboardIndicators {
    feedback?: { total: number; satisfaction_rate: number | null };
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
