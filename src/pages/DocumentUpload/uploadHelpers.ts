import { type ApiError, isUnauthorized, normalizeApiError } from '../../utils/errors.ts';
import type { DocumentStatus } from '../../utils/documentStatus.ts';

export interface SupportedFormatsConfig {
    extensions: string[];
    max_file_size_bytes: number;
    max_file_size_mb?: number;
    ocr_available?: boolean;
    ocr_reason?: string | null;
}

export const DEFAULT_SUPPORTED_FORMATS: SupportedFormatsConfig = {
    extensions: ['.pdf', '.docx', '.txt', '.md', '.csv', '.png', '.jpg', '.jpeg', '.tiff', '.tif'],
    max_file_size_bytes: 50 * 1024 * 1024,
    max_file_size_mb: 50,
    ocr_available: true,
};

const EXTENSION_MIME_MAP: Record<string, string> = {
    '.pdf': 'application/pdf',
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    '.doc': 'application/msword',
    '.txt': 'text/plain',
    '.md': 'text/markdown',
    '.csv': 'text/csv',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.tiff': 'image/tiff',
    '.tif': 'image/tiff',
};

export function buildDropzoneAccept(extensions: string[]): Record<string, string[]> {
    const normalized = extensions.length > 0 ? extensions : DEFAULT_SUPPORTED_FORMATS.extensions;
    const accept: Record<string, string[]> = {};

    for (const rawExt of normalized) {
        const ext = rawExt.startsWith('.') ? rawExt.toLowerCase() : `.${rawExt.toLowerCase()}`;
        const mime = EXTENSION_MIME_MAP[ext] ?? 'application/octet-stream';
        if (!accept[mime]) {
            accept[mime] = [];
        }
        if (!accept[mime].includes(ext)) {
            accept[mime].push(ext);
        }
    }

    return accept;
}

export function formatAllowedExtensionsLabel(extensions: string[]): string {
    return extensions.map((ext) => ext.replace(/^\./, '').toUpperCase()).join(', ');
}

/** Why a file cannot be uploaded. The upload library names MIME types and bytes. */
export function rejectionReason(
    error: { code: string; message: string },
    { extensions, max_file_size_bytes }: SupportedFormatsConfig,
): string {
    if (error.code === 'file-invalid-type') {
        return `this file type is not supported. Use ${formatAllowedExtensionsLabel(extensions)}.`;
    }
    if (error.code === 'file-too-large') {
        return `the file is larger than ${Math.round(max_file_size_bytes / 1024 / 1024)} MB.`;
    }
    return error.message;
}

/** The upload failed, or it arrived and the server could not process it. */
export function canRetryUpload(item: { uploadStatus: string }, processingStatus?: DocumentStatus): boolean {
    return (
        item.uploadStatus === 'error' ||
        (item.uploadStatus === 'uploaded' && processingStatus === 'failed')
    );
}

export function countPendingUploads(items: Array<{ uploadStatus: string }>): number {
    return items.filter((item) => item.uploadStatus === 'idle' || item.uploadStatus === 'error').length;
}

/** How often the page asks for progress. One request covers every document. */
export const POLL_INTERVAL_MS = 3000;

/** How long to wait after a failed poll. A 429 says when to come back. */
export function pollDelayAfterError(error: unknown): number {
    const retryAfter = normalizeApiError(error).retryAfterSeconds ?? 0;
    return Math.max(POLL_INTERVAL_MS, retryAfter * 1000);
}

/**
 * Call `poll` until the returned function is called or `poll` resolves to null.
 * It resolves to the delay before the next call.
 */
export function startPolling(poll: (stopped: () => boolean) => Promise<number | null>): () => void {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const run = async () => {
        const delay = await poll(() => stopped);
        if (!stopped && delay !== null) timer = setTimeout(run, delay);
    };
    timer = setTimeout(run, POLL_INTERVAL_MS);
    return () => {
        stopped = true;
        clearTimeout(timer);
    };
}

export interface BoundedQueueOptions<T, R> {
    maxConcurrent?: number;
    maxRetriesOn429?: number;
    sleep?: (ms: number) => Promise<void>;
    /** Called as soon as an item succeeds or finally fails. */
    onItemSettled?: (result: SettledResult<T, R>) => void;
    shouldContinue?: () => boolean;
}

type SettledResult<T, R> =
    | { item: T; status: 'fulfilled'; value: R }
    | { item: T; status: 'rejected'; error: ApiError };

/** An expired session or a closed page leaves the rest of the queue not started. */
export type QueueResult<T, R> = SettledResult<T, R> | { item: T; status: 'not-started' };

export async function runBoundedUploadQueue<T, R>(
    items: T[],
    worker: (item: T) => Promise<R>,
    options?: BoundedQueueOptions<T, R>,
): Promise<Array<QueueResult<T, R>>> {
    if (items.length === 0) return [];

    const maxConcurrent = Math.max(1, options?.maxConcurrent ?? 2);
    const maxRetriesOn429 = Math.max(0, options?.maxRetriesOn429 ?? 2);
    const sleepFn =
        options?.sleep ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));

    const results: Array<QueueResult<T, R>> = items.map((item) => ({
        item,
        status: 'not-started',
    }));
    let nextIndex = 0;
    let activeCooldown: Promise<void> | null = null;
    // After a 401 every further upload would fail the same way.
    let sessionExpired = false;
    const shouldStop = () => sessionExpired || options?.shouldContinue?.() === false;

    const triggerCooldown = async (backoffMs: number): Promise<void> => {
        if (!activeCooldown) {
            activeCooldown = sleepFn(backoffMs).finally(() => {
                activeCooldown = null;
            });
        }
        await activeCooldown;
    };

    const runWorker = async (): Promise<void> => {
        while (nextIndex < items.length) {
            if (shouldStop()) {
                return;
            }
            const currentIndex = nextIndex;
            nextIndex += 1;

            const item = items[currentIndex];

            for (let attempt = 0; attempt <= maxRetriesOn429; attempt += 1) {
                if (activeCooldown) {
                    await activeCooldown;
                }
                if (shouldStop()) {
                    break;
                }
                try {
                    const value = await worker(item);
                    results[currentIndex] = { item, status: 'fulfilled', value };
                    break;
                } catch (error) {
                    const normalized = normalizeApiError(error);
                    // Recorded before any retry, so an item abandoned mid-retry still
                    // reports as failed instead of looking like it never started.
                    results[currentIndex] = { item, status: 'rejected', error: normalized };
                    if (isUnauthorized(normalized)) {
                        sessionExpired = true;
                    }
                    if (normalized.statusCode === 429 && attempt < maxRetriesOn429) {
                        const retrySeconds = normalized.retryAfterSeconds ?? 5;
                        await triggerCooldown(Math.max(0, retrySeconds * 1000));
                        continue;
                    }
                    break;
                }
            }
            const result = results[currentIndex];
            if (result.status !== 'not-started') options?.onItemSettled?.(result);
        }
    };

    const workerCount = Math.min(maxConcurrent, items.length);
    await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
    return results;
}
