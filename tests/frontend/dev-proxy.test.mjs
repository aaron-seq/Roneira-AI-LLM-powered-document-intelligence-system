import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import http from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, test } from 'vitest';
import { createServer } from 'vite';

let api;
let dev;
let port;
// Its own cache, so a dev server that is already running is left alone.
const cacheDir = mkdtempSync(join(tmpdir(), 'vite-proxy-test-'));

beforeAll(async () => {
    api = http.createServer((request, response) => response.end(`http ${request.url}`));
    api.on('upgrade', (request, socket) => {
        socket.end(
            'HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n' +
                `X-Path: ${request.url}\r\n\r\n`,
        );
    });
    api.listen(0, '127.0.0.1');
    await once(api, 'listening');

    process.env.VITE_API_BASE_URL = `http://127.0.0.1:${api.address().port}`;
    dev = await createServer({
        cacheDir,
        logLevel: 'silent',
        server: { port: 0 },
        // No pages are served, and closing while Vite bundles them can hang.
        optimizeDeps: { noDiscovery: true, include: [] },
    });
    await dev.listen();
    port = dev.httpServer.address().port;
});

afterAll(async () => {
    await dev?.close();
    api?.close();
    delete process.env.VITE_API_BASE_URL;
    rmSync(cacheDir, { recursive: true, force: true });
});

test('the dev server passes API requests to the backend', async () => {
    const response = await fetch(`http://127.0.0.1:${port}/api/health`);
    assert.equal(await response.text(), 'http /api/health');
});

test('the dev server passes the document WebSocket to the backend', async () => {
    const path = '/api/documents/ws/tab-1';
    const request = http.get({
        host: '127.0.0.1',
        port,
        path,
        headers: {
            Connection: 'Upgrade',
            Upgrade: 'websocket',
            'Sec-WebSocket-Version': '13',
            'Sec-WebSocket-Key': 'dGhlIHNhbXBsZSBub25jZQ==',
        },
        signal: AbortSignal.timeout(10_000),
    });
    const [response, socket] = await once(request, 'upgrade');
    socket.destroy();
    assert.equal(response.headers['x-path'], path);
});
