import axios, { AxiosError } from 'axios';
import { ApiError, normalizeApiError, UNAUTHORIZED_EVENT } from '../utils/errors.ts';

// Environment variable input (same-origin '/api' proxy by default)
const API_BASE_URL = import.meta.env?.VITE_API_URL || '/api';

export { ApiError, UNAUTHORIZED_EVENT };

/**
 * As long as nginx waits. The model alone may take OLLAMA_TIMEOUT (120s), and
 * giving up first would hide the server's own fallback answer.
 */
export const CHAT_TIMEOUT_MS = 300000;

export const apiClient = axios.create({
    baseURL: API_BASE_URL,
    headers: {
        'Content-Type': 'application/json',
    },
    // Room for large multi-page uploads.
    timeout: 120000,
});

// Interceptor: Request (Auth + Telemetry)
apiClient.interceptors.request.use((config) => {
    // 1. Auth Token
    const token = localStorage.getItem('token');
    if (token) {
        config.headers.Authorization = `Bearer ${token}`;
    }

    // 2. Correlation ID for Telemetry
    // WHY: Propagating a request ID allows us to trace a specific user action
    // from the frontend button click all the way to the backend database query.
    // crypto.randomUUID is native in every browser this app supports, so the
    // `uuid` package earned nothing but an install and a CVE.
    const requestId = crypto.randomUUID();
    config.headers['X-Request-ID'] = requestId;
    config.headers['X-Correlation-ID'] = requestId;

    return config;
});

// Interceptor: Response (Error Handling)
apiClient.interceptors.response.use(
    (response) => response,
    async (error: AxiosError) => {
        // With `responseType: 'blob'` the error body is a Blob too, which hides `detail`.
        if (error.response?.data instanceof Blob) {
            const body = await error.response.data.text();
            try {
                error.response.data = JSON.parse(body);
            } catch {
                error.response.data = body;
            }
        }

        const apiError = normalizeApiError(error);
        const requestUrl = String(error.config?.url ?? '');
        const isAuthCredentialRequest =
            requestUrl.includes('/auth/token') || requestUrl.includes('/auth/login');

        if (apiError.statusCode !== undefined && apiError.statusCode >= 500) {
            console.error(
                `Server Error [${apiError.statusCode}]:`,
                apiError.message,
                apiError.correlationId ? `correlation_id=${apiError.correlationId}` : '',
            );
        } else if (apiError.statusCode === 401 && !isAuthCredentialRequest) {
            console.warn('Authentication token expired or invalid.');
            localStorage.removeItem('token');
            if (typeof window !== 'undefined') {
                window.dispatchEvent(
                    new CustomEvent(UNAUTHORIZED_EVENT, {
                        detail: { url: requestUrl, message: apiError.message },
                    }),
                );
            }
        }

        return Promise.reject(apiError);
    },
);
