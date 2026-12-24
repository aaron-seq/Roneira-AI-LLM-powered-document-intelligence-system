import assert from 'node:assert/strict';
import { test } from 'vitest';
import { isInProgress } from '../../src/utils/documentStatus.ts';

test('pages ask again only while the server still works on a document', () => {
    for (const status of ['queued', 'processing']) assert.equal(isInProgress(status), true);
    for (const status of ['completed', 'failed']) assert.equal(isInProgress(status), false);
});

test('a status this app does not know does not keep it asking for ever', () => {
    for (const status of ['archived', '', undefined]) assert.equal(isInProgress(status), false);
});
