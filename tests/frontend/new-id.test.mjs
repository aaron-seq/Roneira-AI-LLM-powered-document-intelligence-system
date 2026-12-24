import assert from 'node:assert/strict';
import { onTestFinished, test } from 'vitest';
import { newId } from '../../src/utils/newId.ts';

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

test('newId returns distinct v4 UUIDs', () => {
    assert.match(newId(), UUID_V4);
    assert.notEqual(newId(), newId());
});

test('newId works where the browser has no crypto.randomUUID, as on plain HTTP', () => {
    const original = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
    onTestFinished(() => Object.defineProperty(globalThis, 'crypto', original));
    const getRandomValues = crypto.getRandomValues.bind(crypto);
    Object.defineProperty(globalThis, 'crypto', { configurable: true, value: { getRandomValues } });
    assert.equal(crypto.randomUUID, undefined);

    const ids = new Set(Array.from({ length: 200 }, newId));
    assert.equal(ids.size, 200);
    for (const id of ids) assert.match(id, UUID_V4);
});
