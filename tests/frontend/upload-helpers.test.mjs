import assert from 'node:assert/strict';
import test from 'node:test';
import { ApiError } from '../../src/utils/errors.ts';
import {
    buildDropzoneAccept,
    canRetryUpload,
    countPendingUploads,
    DEFAULT_SUPPORTED_FORMATS,
    extractOcrSkippedPages,
    formatAllowedExtensionsLabel,
    runBoundedUploadQueue,
    shouldStopPollingOnError,
    stopAllPolls,
    stopPoll,
} from '../../src/pages/DocumentUpload/uploadHelpers.ts';

test('DEFAULT_SUPPORTED_FORMATS matches backend allow-list and 50MB cap', () => {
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

test('extractOcrSkippedPages extracts and sorts skipped pages from status or metadata', () => {
    assert.deepEqual(extractOcrSkippedPages({ ocr_skipped_pages: [5, 2, 5] }), [2, 5]);
    assert.deepEqual(extractOcrSkippedPages({ metadata: { ocr_skipped_pages: [3, 1] } }), [1, 3]);
    assert.deepEqual(extractOcrSkippedPages({ pages_without_text_layer: [4] }), [4]);
    assert.deepEqual(extractOcrSkippedPages({}), []);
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

test('runBoundedUploadQueue caps concurrency at maxConcurrent=2 for 25 files', async () => {
    const items = Array.from({ length: 25 }, (_, idx) => idx);
    let active = 0;
    let peak = 0;

    const results = await runBoundedUploadQueue(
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

test('stopPoll, stopAllPolls, and shouldStopPollingOnError manage polling lifecycle', () => {
    const cleared = [];
    const polls = {
        a: 101,
        b: 102,
    };
    stopPoll(polls, 'a', (handle) => cleared.push(handle));
    assert.deepEqual(cleared, [101]);
    assert.equal('a' in polls, false);
    assert.equal('b' in polls, true);

    stopAllPolls(polls, (handle) => cleared.push(handle));
    assert.deepEqual(cleared, [101, 102]);
    assert.deepEqual(polls, {});

    assert.equal(shouldStopPollingOnError(new ApiError('Not found', 404)), true);
    assert.equal(shouldStopPollingOnError(new ApiError('Unauthorized', 401)), true);
    assert.equal(shouldStopPollingOnError(new ApiError('Temporary error', 503)), false);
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
    assert.equal(results.filter(Boolean).length, 1);
});

test('#86 runBoundedUploadQueue stops after a 401 and leaves the rest retryable', async () => {
    const started = [];
    const results = await runBoundedUploadQueue(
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

    assert.deepEqual(started, ['doc-1', 'doc-2']);
    // doc-1 was waiting to retry: it must report as failed, not stay "uploading".
    assert.equal(results[0].status, 'rejected');
    assert.equal(results[1].error.statusCode, 401);
    // Never started, so the page keeps them queued.
    assert.equal(results[2], undefined);
    assert.equal(results[3], undefined);
});
