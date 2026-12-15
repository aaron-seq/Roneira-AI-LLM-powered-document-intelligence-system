import assert from 'node:assert/strict';
import test from 'node:test';
import {
    describeHealth,
    formatFeedback,
    formatFileSize,
    getStatusMeta,
} from '../../src/pages/Dashboard/indicators.ts';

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
