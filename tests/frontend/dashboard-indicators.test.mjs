import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    describeHealth,
    filterByName,
    formatFeedback,
    formatFileSize,
    getStatusMeta,
    listQueries,
    mergeListings,
    PAGE_SIZE,
    rangeLabel,
    searchIndexNotice,
} from '../../src/pages/Dashboard/indicators.ts';

test('#85 loading more asks for every row on screen again, from the first', () => {
    assert.deepEqual(listQueries(PAGE_SIZE, 'all'), [{ limit: 10, offset: 0 }]);
    assert.deepEqual(listQueries(30, 'failed'), [{ limit: 30, offset: 0, status_filter: 'failed' }]);
    // The API returns at most 100 rows at a time.
    assert.deepEqual(listQueries(230, 'all'), [
        { limit: 100, offset: 0 },
        { limit: 100, offset: 100 },
        { limit: 30, offset: 200 },
    ]);
});

test('#85 rows that move between two requests are listed once', () => {
    const rows = (...ids) => ids.map((document_id) => ({ document_id }));
    const listing = mergeListings([
        { documents: rows('a', 'b'), total: 4 },
        { documents: rows('b', 'c', 'd'), total: 5 },
    ]);
    assert.deepEqual(listing, { documents: rows('a', 'b', 'c', 'd'), total: 5 });
    assert.deepEqual(mergeListings([{}]), { documents: [], total: 0 });
});

test('#85 the name filter looks at the loaded documents only, and says so', () => {
    const documents = [
        { document_id: 'd1', filename: 'Invoice March.pdf' },
        { document_id: 'd2', filename: 'notes.txt' },
        { document_id: 'invoice-id', filename: null },
    ];
    const names = (text) => filterByName(documents, text).map((d) => d.document_id);
    assert.deepEqual(names(' invoice '), ['d1', 'invoice-id']);
    assert.deepEqual(names(''), ['d1', 'd2', 'invoice-id']);
    assert.deepEqual(names('missing'), []);

    assert.equal(rangeLabel(0, 0), '0 documents');
    assert.equal(rangeLabel(20, 25), 'Showing 20 of 25');
    assert.equal(rangeLabel(20, 25, 1), '1 match in the first 20 of 25');
    assert.equal(rangeLabel(20, 25, 0), '0 matches in the first 20 of 25');
});

test('a search index that needs work is reported in the words of the server', () => {
    const index = (component) => searchIndexNotice({ vector_store: component });
    const detail = 'Some documents are missing from the index. Index them again.';
    assert.equal(index({ status: 'degraded', detail }), detail);
    assert.match(index({ status: 'degraded' }), /search index/i);
    // When it works, the detail is internal: "backend=faiss, chunks=12".
    assert.equal(index({ status: 'ok', detail: 'backend=faiss, chunks=12' }), null);
    assert.equal(searchIndexNotice(undefined), null);
});

for (const [name, input, expected] of [
    ['missing metrics are unavailable', undefined, 'Unavailable'],
    ['legacy accuracy does not substitute for feedback', { accuracy: 100 }, 'Unavailable'],
    ['zero votes are not rated', { feedback: { total: 0, satisfaction_rate: null } }, 'Not rated'],
    ['zero positive votes remain zero percent', { feedback: { total: 2, satisfaction_rate: 0 } }, '0.0%'],
    ['rated feedback uses the measured fraction', { feedback: { total: 4, satisfaction_rate: 0.75 } }, '75.0%'],
]) {
    test(name, () => assert.equal(formatFeedback(input), expected));
}

for (const [status, expected] of [
    ['healthy', 'Services available'],
    ['starting', 'Models loading'],
    ['degraded', 'Reduced capabilities'],
    ['unhealthy', 'Service unavailable'],
    [undefined, 'Health unavailable'],
    ['unexpected', 'Health unavailable'],
]) {
    test(`health status ${status} is reported honestly`, () => {
        assert.equal(describeHealth(status), expected);
    });
}

test('formatFileSize formats bytes cleanly into B, KB, and MB', () => {
    assert.equal(formatFileSize(0), '0 B');
    assert.equal(formatFileSize(512), '512 B');
    assert.equal(formatFileSize(2048), '2.0 KB');
    assert.equal(formatFileSize(1572864), '1.50 MB');
});

test('getStatusMeta distinguishes failed (error) from processing (warning) and completed (success)', () => {
    assert.equal(getStatusMeta('failed').tone, 'error');
    assert.equal(getStatusMeta('processing').tone, 'warning');
    assert.equal(getStatusMeta('queued').tone, 'info');
    assert.equal(getStatusMeta('completed').tone, 'success');
    assert.deepEqual(getStatusMeta('archived'), { label: 'ARCHIVED', tone: 'default' });
});
