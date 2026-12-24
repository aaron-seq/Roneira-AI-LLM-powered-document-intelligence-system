import assert from 'node:assert/strict';
import { beforeEach, test, vi } from 'vitest';
import { AxiosError } from 'axios';
import { apiClient, UNAUTHORIZED_EVENT } from '../../src/api/client.ts';
import { deleteDocument, uploadDocument } from '../../src/api/documents.ts';

let token;
let expiredEvents;

Object.defineProperty(globalThis, 'localStorage', {
    configurable: true,
    value: {
        getItem: () => token,
        removeItem: () => {
            token = null;
        },
    },
});
globalThis.window = new EventTarget();
globalThis.window.addEventListener(UNAUTHORIZED_EVENT, () => {
    expiredEvents += 1;
});

beforeEach(() => {
    token = 'stored-token';
    expiredEvents = 0;
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    vi.spyOn(console, 'warn').mockImplementation(() => undefined);
});

/** Answer every request with one HTTP response, as axios's own adapters would. */
function respondWith(status, data, headers = {}) {
    apiClient.defaults.adapter = async (config) => {
        const response = { status, data, headers, config, statusText: '' };
        if (status < 400) return response;
        throw new AxiosError(
            `Request failed with status code ${status}`,
            undefined,
            config,
            {},
            response,
        );
    };
}

test('requests carry the stored bearer token and a correlation ID', async () => {
    respondWith(200, {});
    const { config } = await apiClient.get('/documents');
    assert.equal(config.headers.Authorization, 'Bearer stored-token');
    assert.ok(config.headers['X-Correlation-ID']);
});

test('a 401 clears the token and announces the expired session once', async () => {
    respondWith(401, { detail: 'Invalid or expired token.' });
    await assert.rejects(apiClient.get('/auth/me'), { statusCode: 401 });
    assert.equal(token, null);
    assert.equal(expiredEvents, 1);
});

test('#83 an outage during /auth/me keeps the token and the session', async () => {
    for (const status of [429, 500, 503]) {
        respondWith(status, { detail: 'Busy' });
        await assert.rejects(apiClient.get('/auth/me'), { statusCode: status });
    }
    apiClient.defaults.adapter = async (config) => {
        throw new AxiosError('Network Error', 'ERR_NETWORK', config, {});
    };
    await assert.rejects(apiClient.get('/auth/me'), { statusCode: undefined });

    assert.equal(token, 'stored-token');
    assert.equal(expiredEvents, 0);
});

test('a wrong password is not reported as an expired session', async () => {
    respondWith(401, { detail: 'Invalid username or password' });
    await assert.rejects(apiClient.post('/auth/token', 'x'), { statusCode: 401 });
    assert.equal(token, 'stored-token');
    assert.equal(expiredEvents, 0);
});

test('#86 the server detail survives when the error body arrives as a Blob', async () => {
    respondWith(410, new Blob([JSON.stringify({ detail: 'The source file is gone.' })]));
    await assert.rejects(apiClient.get('/documents/1/source', { responseType: 'blob' }), {
        statusCode: 410,
        message: 'The source file is gone.',
    });

    respondWith(502, new Blob(['<html><body>502 Bad Gateway</body></html>']));
    await assert.rejects(apiClient.get('/documents/1/source', { responseType: 'blob' }), {
        statusCode: 502,
        message: 'Server error occurred. Please try again.',
    });
});

test('an upload has no time limit, which would end a slow but working transfer', async () => {
    let sent;
    apiClient.defaults.adapter = async (config) => {
        sent = config;
        config.onUploadProgress({ loaded: 1, total: 3 });
        config.onUploadProgress({ loaded: 5 });
        return { status: 202, data: { document_id: 'd1' }, headers: {}, config, statusText: '' };
    };
    const progress = [];
    const file = new File(['text'], 'scan.pdf');
    assert.equal(await uploadDocument(file, (percent) => progress.push(percent)), 'd1');
    assert.equal(sent.timeout, 0);
    assert.equal(sent.data.get('file').name, 'scan.pdf');
    assert.deepEqual(progress, [33], 'an unknown total gives no percentage');

    respondWith(200, {});
    const { config } = await apiClient.get('/documents');
    assert.ok(config.timeout > 0, 'other requests keep their limit');
});

test('#85 deleting a document that is already gone succeeds, other failures do not', async () => {
    respondWith(200, { deleted: true });
    assert.deepEqual(await deleteDocument('d1'), { alreadyGone: false });
    respondWith(404, { detail: 'Document not found' });
    assert.deepEqual(await deleteDocument('d1'), { alreadyGone: true });
    respondWith(503, { detail: 'Database unavailable' });
    await assert.rejects(deleteDocument('d1'), { statusCode: 503 });
});
