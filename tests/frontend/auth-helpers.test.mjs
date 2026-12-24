import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
    readSessionChange,
    signOutOfEveryTab,
    TOKEN_STORAGE_KEY,
} from '../../src/contexts/authHelpers.ts';

/** localStorage as another tab sees it: one `storage` event per change. */
function watchedStorage(token) {
    const events = [];
    const values = new Map([[TOKEN_STORAGE_KEY, token]]);
    const change = (key, newValue) => {
        events.push({ key, oldValue: values.get(key) ?? null, newValue });
        if (newValue === null) values.delete(key);
        else values.set(key, newValue);
    };
    return {
        events,
        getItem: (key) => values.get(key) ?? null,
        setItem: (key, value) => change(key, value),
        removeItem: (key) => change(key, null),
    };
}

test('signing out leaves no token and tells other tabs once', () => {
    const storage = watchedStorage('demo-token');
    signOutOfEveryTab(storage);
    assert.equal(storage.getItem(TOKEN_STORAGE_KEY), null);
    assert.deepEqual(storage.events.map(readSessionChange).filter(Boolean), ['signed-out']);
});

test('an expired session is not mistaken for signing out, which clears conversations', () => {
    const storage = watchedStorage('demo-token');
    storage.removeItem(TOKEN_STORAGE_KEY);
    assert.deepEqual(storage.events.map(readSessionChange), ['expired']);
});

test('a sign-in elsewhere is noticed, with or without a session here', () => {
    const storage = watchedStorage('demo-token');
    storage.setItem(TOKEN_STORAGE_KEY, 'admin-token');
    signOutOfEveryTab(storage);
    storage.setItem(TOKEN_STORAGE_KEY, 'demo-token');
    assert.deepEqual(storage.events.map(readSessionChange).filter(Boolean), [
        'signed-in',
        'signed-out',
        'signed-in',
    ]);
});

test('other keys are ignored, and clearing all site data signs out', () => {
    assert.equal(readSessionChange({ key: 'theme', oldValue: null, newValue: 'dark' }), null);
    assert.equal(readSessionChange({ key: null, oldValue: null, newValue: null }), 'signed-out');
});
