import assert from 'node:assert/strict';
import test from 'node:test';
import {
    describeHealth,
    formatFeedback,
    formatFileSize,
    getStatusMeta,
    lastPageIfEmptied,
    listQuery,
    rangeLabel,
} from '../../src/pages/Dashboard/indicators.ts';

test('#85 the list pages through every document and filters by status', () => {
    assert.deepEqual(listQuery(0, 'all'), { limit: 10, offset: 0 });
    assert.deepEqual(listQuery(2, 'failed'), { limit: 10, offset: 20, status_filter: 'failed' });
    assert.equal(rangeLabel(0, 0, 0), '0 documents');
    assert.equal(rangeLabel(2, 5, 25), 'Showing 21–25 of 25');
});

test('#85 deleting the last row of a page moves to the last page that has rows', () => {
    assert.equal(lastPageIfEmptied(2, 0, 20), 1);
    assert.equal(lastPageIfEmptied(5, 0, 11), 1);
    assert.equal(lastPageIfEmptied(2, 1, 21), null, 'the page still has rows');
    assert.equal(lastPageIfEmptied(0, 0, 3), null, 'already on the first page');
    assert.equal(lastPageIfEmptied(1, 0, 0), null, 'nothing left to show');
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
});
