import assert from 'node:assert/strict';
import { afterEach, beforeEach, test, vi } from 'vitest';
import { ApiError } from '../../src/utils/errors.ts';
import {
    buildDropzoneAccept,
    canRetryUpload,
    countPendingUploads,
    DEFAULT_SUPPORTED_FORMATS,
    formatAllowedExtensionsLabel,
    POLL_INTERVAL_MS,
    pollDelayAfterError,
    runBoundedUploadQueue,
    startPolling,
} from '../../src/pages/DocumentUpload/uploadHelpers.ts';

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

test('the fallback formats cover the documented types and the 50MB cap', () => {
    for (const ext of ['.pdf', '.docx', '.txt', '.md', '.csv', '.png', '.jpg', '.jpeg', '.tiff', '.tif']) {
        assert.ok(DEFAULT_SUPPORTED_FORMATS.extensions.includes(ext), `Missing ${ext}`);
    }
    assert.equal(DEFAULT_SUPPORTED_FORMATS.max_file_size_bytes, 50 * 1024 * 1024);
});

test('buildDropzoneAccept maps all supported extensions cleanly', () => {
    const accept = buildDropzoneAccept(DEFAULT_SUPPORTED_FORMATS.extensions);
    const allMappedExtensions = Object.values(accept).flat();
    for (const ext of DEFAULT_SUPPORTED_FORMATS.extensions) {
        assert.ok(allMappedExtensions.includes(ext), `Dropzone accept missing ${ext}`);
    }
    assert.ok(accept['application/pdf']?.includes('.pdf'));
    assert.ok(accept['image/png']?.includes('.png'));
});

test('formatAllowedExtensionsLabel produces clean uppercase summary', () => {
    const label = formatAllowedExtensionsLabel(['.pdf', '.docx', '.txt']);
    assert.equal(label, 'PDF, DOCX, TXT');
});

test('retry helpers allow retrying error items and count idle + error as uploadable', () => {
    assert.equal(canRetryUpload({ uploadStatus: 'error' }), true);
    assert.equal(canRetryUpload({ uploadStatus: 'idle' }), false);
    assert.equal(
        countPendingUploads([
            { uploadStatus: 'idle' },
            { uploadStatus: 'error' },
            { uploadStatus: 'uploaded' },
            { uploadStatus: 'uploading' },
        ]),
        2,
    );
});

test('a file that was uploaded but not processed can be retried, not one still in work', () => {
    const uploaded = { uploadStatus: 'uploaded' };
    assert.equal(canRetryUpload(uploaded, 'failed'), true);
    for (const status of ['queued', 'processing', 'completed', undefined]) {
        assert.equal(canRetryUpload(uploaded, status), false);
    }
    // Sending it again makes a second document, so the button for all files leaves it out.
    assert.equal(countPendingUploads([uploaded]), 0);
});

test('runBoundedUploadQueue caps concurrency at maxConcurrent=2 for 25 files', async () => {
    const items = Array.from({ length: 25 }, (_, idx) => idx);
    let active = 0;
    let peak = 0;

    const queue = runBoundedUploadQueue(
        items,
        async (item) => {
            active += 1;
            peak = Math.max(peak, active);
            await new Promise((resolve) => setTimeout(resolve, 2));
            active -= 1;
            return item * 2;
        },
        { maxConcurrent: 2 },
    );
    await vi.runAllTimersAsync();
    const results = await queue;

    assert.equal(peak, 2);
    assert.equal(results.length, 25);
    assert.ok(results.every((r) => r.status === 'fulfilled'));
});

test('runBoundedUploadQueue backs off on 429 using Retry-After and retries cleanly', async () => {
    const attempts = new Map();
    const sleeps = [];

    const results = await runBoundedUploadQueue(
        ['doc-a', 'doc-b'],
        async (id) => {
            const count = (attempts.get(id) ?? 0) + 1;
            attempts.set(id, count);
            if (id === 'doc-a' && count === 1) {
                throw new ApiError('Rate limit exceeded', 429, undefined, { retryAfterSeconds: 2 });
            }
            return `uploaded:${id}`;
        },
        {
            maxConcurrent: 2,
            maxRetriesOn429: 2,
            sleep: async (ms) => {
                sleeps.push(ms);
            },
        },
    );

    assert.deepEqual(sleeps, [2000]);
    assert.equal(attempts.get('doc-a'), 2);
    assert.ok(results.every((r) => r.status === 'fulfilled'));
});

test('#86 polling ends when it is stopped, even with a request in flight', async () => {
    let calls = 0;
    let answer;
    let sawStop;
    const stop = startPolling(async (stopped) => {
        calls += 1;
        const delay = await new Promise((resolve) => {
            answer = resolve;
        });
        sawStop = stopped();
        return delay;
    });

    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    assert.equal(calls, 1);
    answer(5000);
    await vi.advanceTimersByTimeAsync(4999);
    assert.equal(calls, 1, 'waits for the delay it was given');
    await vi.advanceTimersByTimeAsync(1);
    assert.equal(calls, 2);

    stop();
    answer(5000);
    await vi.advanceTimersByTimeAsync(60000);
    assert.equal(calls, 2);
    assert.equal(sawStop, true);

    // Nothing left to watch, or signed out: it ends by itself.
    startPolling(async () => {
        calls += 1;
        return null;
    });
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS);
    await vi.advanceTimersByTimeAsync(60000);
    assert.equal(calls, 3);
});

test('#86 a failed poll waits as long as the server asked before trying again', () => {
    assert.equal(pollDelayAfterError(new ApiError('Slow down', 429, undefined, { retryAfterSeconds: 42 })), 42000);
    assert.equal(pollDelayAfterError(new ApiError('Unavailable', 503)), POLL_INTERVAL_MS);
    // One request per tick has to leave most of the 60-a-minute limit for the user.
    assert.ok(60000 / POLL_INTERVAL_MS <= 30);
});

test('#62 a failed upload is reported when it fails, not when the batch ends', async () => {
    const events = [];
    const queue = runBoundedUploadQueue(
        ['bad', 'slow'],
        async (name) => {
            if (name === 'bad') throw new ApiError('Too large', 413);
            await new Promise((resolve) => setTimeout(resolve, 20));
            events.push('slow finished');
        },
        { onItemSettled: ({ item, status }) => events.push(`${item} ${status}`) },
    );
    await vi.runAllTimersAsync();
    await queue;
    assert.deepEqual(events, ['bad rejected', 'slow finished', 'slow fulfilled']);
});

test('runBoundedUploadQueue stops launching remaining items when shouldContinue returns false', async () => {
    const started = [];
    let keepRunning = true;

    const results = await runBoundedUploadQueue(
        ['doc-1', 'doc-2', 'doc-3', 'doc-4'],
        async (id) => {
            started.push(id);
            if (id === 'doc-1') {
                keepRunning = false;
            }
            return id;
        },
        {
            maxConcurrent: 1,
            shouldContinue: () => keepRunning,
        },
    );

    assert.deepEqual(started, ['doc-1']);
    assert.equal(results.filter((r) => r.status !== 'not-started').length, 1);
});

test('#86 runBoundedUploadQueue stops after a 401 and leaves the rest retryable', async () => {
    const started = [];
    const queue = runBoundedUploadQueue(
        ['doc-1', 'doc-2', 'doc-3', 'doc-4'],
        async (id) => {
            started.push(id);
            if (id === 'doc-1') {
                throw new ApiError('Rate limit exceeded', 429, undefined, { retryAfterSeconds: 1 });
            }
            throw new ApiError('Token expired', 401);
        },
        { maxConcurrent: 2, sleep: () => new Promise((resolve) => setTimeout(resolve, 5)) },
    );
    await vi.runAllTimersAsync();
    const results = await queue;

    assert.deepEqual(started, ['doc-1', 'doc-2']);
    // doc-1 was waiting to retry: it must report as failed, not stay "uploading".
    assert.equal(results[0].status, 'rejected');
    assert.equal(results[1].error.statusCode, 401);
    // Never started, so the page keeps them queued.
    assert.deepEqual(results.slice(2), [
        { item: 'doc-3', status: 'not-started' },
        { item: 'doc-4', status: 'not-started' },
    ]);
});
