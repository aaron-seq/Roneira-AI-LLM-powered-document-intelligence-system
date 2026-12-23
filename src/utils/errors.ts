export const UNAUTHORIZED_EVENT = 'roneira:unauthorized';

export interface ApiErrorOptions {
    errorCode?: string;
    correlationId?: string;
    retryAfterSeconds?: number;
}

export class ApiError extends Error {
    statusCode?: number;
    details?: unknown;
    errorCode?: string;
    correlationId?: string;
    retryAfterSeconds?: number;

    constructor(
        message: string,
        statusCode?: number,
        details?: unknown,
        options?: ApiErrorOptions,
    ) {
        super(message);
        this.name = 'ApiError';
        this.statusCode = statusCode;
        this.details = details;
        this.errorCode = options?.errorCode;
        this.correlationId = options?.correlationId;
        this.retryAfterSeconds = options?.retryAfterSeconds;
    }
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function getHeader(headers: unknown, targetName: string): string | undefined {
    if (!headers || typeof headers !== 'object') return undefined;
    const maybeGetter = headers as { get?: (name: string) => string | null };
    if (typeof maybeGetter.get === 'function') {
        const val = maybeGetter.get(targetName);
        return typeof val === 'string' && val.trim() ? val.trim() : undefined;
    }
    const lowerTarget = targetName.toLowerCase();
    for (const [key, val] of Object.entries(headers as Record<string, unknown>)) {
        if (key.toLowerCase() === lowerTarget && typeof val === 'string' && val.trim()) {
            return val.trim();
        }
    }
    return undefined;
}

export function parseRetryAfter(value: unknown): number | undefined {
    if (typeof value === 'number' && Number.isFinite(value) && value >= 0) {
        return Math.ceil(value);
    }
    if (typeof value !== 'string') return undefined;
    const trimmed = value.trim();
    if (!trimmed) return undefined;
    if (/^\d+$/.test(trimmed)) {
        return Number.parseInt(trimmed, 10);
    }
    const parsedDate = Date.parse(trimmed);
    if (!Number.isNaN(parsedDate)) {
        return Math.max(0, Math.ceil((parsedDate - Date.now()) / 1000));
    }
    return undefined;
}

function formatValidationDetail(detail: unknown[]): string {
    const parts: string[] = [];
    for (const item of detail) {
        if (typeof item === 'string' && item.trim()) {
            parts.push(item.trim());
            continue;
        }
        if (isRecord(item) && typeof item.msg === 'string' && item.msg.trim()) {
            const loc = Array.isArray(item.loc)
                ? item.loc.filter((segment) => segment !== 'body').map(String).join('.')
                : '';
            parts.push(loc ? `${loc}: ${item.msg.trim()}` : item.msg.trim());
        }
    }
    return parts.join('; ');
}

function defaultMessageForStatus(statusCode: number, retryAfterSeconds?: number): string {
    if (statusCode === 401) return 'Authentication required or session expired.';
    if (statusCode === 413) return 'Uploaded file exceeds the maximum allowed size.';
    if (statusCode === 429) {
        return retryAfterSeconds !== undefined
            ? `Rate limit exceeded. Retry in ${retryAfterSeconds}s.`
            : 'Rate limit exceeded. Please retry shortly.';
    }
    if (statusCode >= 500) return 'Server error occurred. Please try again.';
    return `Request failed with status ${statusCode}.`;
}

export function normalizeApiError(error: unknown): ApiError {
    if (error instanceof ApiError) return error;

    if (isRecord(error)) {
        const response = isRecord(error.response) ? error.response : undefined;
        const rawMessage = typeof error.message === 'string' ? error.message.trim() : '';
        const code = typeof error.code === 'string' ? error.code : undefined;

        if (response) {
            const statusCode = typeof response.status === 'number' ? response.status : 500;
            const retryAfterSeconds = parseRetryAfter(getHeader(response.headers, 'retry-after'));
            const data = response.data;
            const dataRecord = isRecord(data) ? data : undefined;
            const errorCode =
                dataRecord && typeof dataRecord.error === 'string' ? dataRecord.error : undefined;
            const correlationId =
                (dataRecord && typeof dataRecord.correlation_id === 'string'
                    ? dataRecord.correlation_id
                    : undefined) ?? getHeader(response.headers, 'x-correlation-id');
            const details = dataRecord ? (dataRecord.details ?? dataRecord.detail) : undefined;

            let message = '';
            if (typeof data === 'string') {
                // A proxy answers with an HTML page; showing its markup helps nobody.
                message = data.trim().startsWith('<') ? '' : data.trim();
            } else if (dataRecord) {
                if (typeof dataRecord.message === 'string' && dataRecord.message.trim()) {
                    message = dataRecord.message.trim();
                } else if (typeof dataRecord.detail === 'string' && dataRecord.detail.trim()) {
                    message = dataRecord.detail.trim();
                } else if (Array.isArray(dataRecord.detail)) {
                    message = formatValidationDetail(dataRecord.detail);
                } else if (
                    isRecord(dataRecord.detail) &&
                    typeof dataRecord.detail.message === 'string'
                ) {
                    message = dataRecord.detail.message.trim();
                }
            }

            if (!message) {
                if (rawMessage && !/^Request failed with status code \d+$/i.test(rawMessage)) {
                    message = rawMessage;
                } else {
                    message = defaultMessageForStatus(statusCode, retryAfterSeconds);
                }
            }
            if (
                statusCode === 429 &&
                retryAfterSeconds !== undefined &&
                !/\b(retry|try again) in\b/i.test(message)
            ) {
                message = `${message} Retry in ${retryAfterSeconds}s.`;
            }

            return new ApiError(message, statusCode, details, {
                errorCode,
                correlationId,
                retryAfterSeconds,
            });
        }

        if ('request' in error && error.request) {
            if (code === 'ECONNABORTED' || /timeout/i.test(rawMessage)) {
                return new ApiError('Request timed out. Please try again.', undefined, undefined, {
                    errorCode: code,
                });
            }
            return new ApiError('Network Error: Unable to reach the server.', undefined, undefined, {
                errorCode: code,
            });
        }

        if (rawMessage) {
            return new ApiError(rawMessage, undefined, undefined, { errorCode: code });
        }
    }

    if (error instanceof Error) {
        return new ApiError(error.message || 'An unexpected error occurred');
    }

    if (typeof error === 'string' && error.trim()) {
        return new ApiError(error.trim());
    }

    return new ApiError('An unexpected error occurred');
}

export function isUnauthorized(error: unknown): boolean {
    return normalizeApiError(error).statusCode === 401;
}

export function isNotFound(error: unknown): boolean {
    return normalizeApiError(error).statusCode === 404;
}

export function signInErrorMessage(error: unknown): string {
    // Deliberately generic for a 401: the API does not reveal whether it was the
    // username or the password that was wrong, and neither should we.
    return isUnauthorized(error)
        ? 'Sign in failed. Check your username and password.'
        : extractErrorMessage(error, 'Sign in failed. Please try again.');
}

export function extractErrorMessage(
    error: unknown,
    fallback = 'An unexpected error occurred',
): string {
    if (error == null) return fallback;
    if (typeof error === 'string') return error.trim() || fallback;
    const normalized = normalizeApiError(error);
    return normalized.message || fallback;
}
