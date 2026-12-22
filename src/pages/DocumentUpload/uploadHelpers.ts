import { isUnauthorized, normalizeApiError } from '../../utils/errors.ts';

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

function asNumberArray(val: unknown): number[] {
    if (!Array.isArray(val)) return [];
    return val.filter((entry): entry is number => typeof entry === 'number' && Number.isFinite(entry));
}

export function extractOcrSkippedPages(payload: unknown): number[] {
    if (!payload || typeof payload !== 'object') return [];
    const obj = payload as Record<string, unknown>;
    const meta =
        obj.metadata && typeof obj.metadata === 'object'
            ? (obj.metadata as Record<string, unknown>)
            : undefined;
    const resultMeta =
        obj.result &&
        typeof obj.result === 'object' &&
        (obj.result as Record<string, unknown>).metadata &&
        typeof (obj.result as Record<string, unknown>).metadata === 'object'
            ? ((obj.result as Record<string, unknown>).metadata as Record<string, unknown>)
            : undefined;

    const candidates = [
        ...asNumberArray(obj.ocr_skipped_pages),
        ...asNumberArray(obj.pages_without_text_layer),
        ...asNumberArray(meta?.ocr_skipped_pages),
        ...asNumberArray(meta?.pages_without_text_layer),
        ...asNumberArray(resultMeta?.ocr_skipped_pages),
        ...asNumberArray(resultMeta?.pages_without_text_layer),
    ];

    return Array.from(new Set(candidates)).sort((a, b) => a - b);
}

export function canRetryUpload(item: { uploadStatus: string }): boolean {
    return item.uploadStatus === 'error';
}

export function countPendingUploads(items: Array<{ uploadStatus: string }>): number {
    return items.filter((item) => item.uploadStatus === 'idle' || item.uploadStatus === 'error').length;
}

export function stopPoll(
    polls: Record<string, ReturnType<typeof setInterval>>,
    docId: string,
    clearFn: (handle: ReturnType<typeof setInterval>) => void = clearInterval,
): void {
    const handle = polls[docId];
    if (handle !== undefined) {
        clearFn(handle);
        delete polls[docId];
    }
}

export function stopAllPolls(
    polls: Record<string, ReturnType<typeof setInterval>>,
    clearFn: (handle: ReturnType<typeof setInterval>) => void = clearInterval,
): void {
    for (const docId of Object.keys(polls)) {
        stopPoll(polls, docId, clearFn);
    }
}

export function shouldStopPollingOnError(error: unknown): boolean {
    const normalized = normalizeApiError(error);
    return normalized.statusCode === 401 || normalized.statusCode === 404;
}

export interface BoundedQueueOptions<T> {
    maxConcurrent?: number;
    maxRetriesOn429?: number;
    sleep?: (ms: number) => Promise<void>;
    onItemStart?: (item: T) => void;
    shouldContinue?: () => boolean;
}

export interface QueueResult<T, R> {
    item: T;
    status: 'fulfilled' | 'rejected';
    value?: R;
    error?: unknown;
}

export async function runBoundedUploadQueue<T, R>(
    items: T[],
    worker: (item: T) => Promise<R>,
    options?: BoundedQueueOptions<T>,
): Promise<Array<QueueResult<T, R>>> {
    if (items.length === 0) return [];

    const maxConcurrent = Math.max(1, options?.maxConcurrent ?? 2);
    const maxRetriesOn429 = Math.max(0, options?.maxRetriesOn429 ?? 2);
    const sleepFn =
        options?.sleep ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));

    const results: Array<QueueResult<T, R>> = new Array(items.length);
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
            options?.onItemStart?.(item);

            for (let attempt = 0; attempt <= maxRetriesOn429; attempt += 1) {
                if (activeCooldown) {
                    await activeCooldown;
                }
                if (shouldStop()) {
                    return;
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
        }
    };

    const workerCount = Math.min(maxConcurrent, items.length);
    await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
    return results;
}
