// @vitest-environment jsdom
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { expect, test, vi } from 'vitest';
import { type ApiRequest, fail, later, openApp, passTime, serve, user } from './app';

/** Holds `count` documents and lists, filters and deletes them as the API does. */
function library(count: number, answers: Parameters<typeof serve>[0] = {}) {
    let documents = Array.from({ length: count }, (_, i) => ({
        document_id: `d${i + 1}`,
        filename: `file-${i + 1}.pdf`,
        status: i % 5 === 4 ? 'failed' : 'completed',
    }));
    return serve({
        'GET /documents': ({ params }: ApiRequest) => {
            const chosen = documents.filter(
                ({ status }) => !params.status_filter || status === params.status_filter,
            );
            const from = Number(params.offset);
            return {
                documents: chosen.slice(from, from + Number(params.limit)),
                total: chosen.length,
            };
        },
        'DELETE /documents/*': ({ path }: ApiRequest) => {
            documents = documents.filter((doc) => !path.endsWith(`/${doc.document_id}`));
            return { deleted: true };
        },
        ...answers,
    });
}

/** As the back button of the browser does. */
function goTo(path: string) {
    act(() => {
        window.history.pushState(null, '', path);
        window.dispatchEvent(new PopStateEvent('popstate'));
    });
}

const rows = () => screen.queryAllByLabelText(/^Delete file-/).length;

test('Load more adds rows, and a refresh keeps them', async () => {
    library(25);
    openApp('/dashboard');
    await screen.findByText('Showing 10 of 25');
    expect(rows()).toBe(10);

    await user.click(screen.getByText('Load more'));
    await screen.findByText('Showing 20 of 25');
    await user.click(screen.getByLabelText('Refresh dashboard'));
    await user.click(screen.getByText('Load more'));
    await screen.findByText('Showing 25 of 25');

    expect(rows()).toBe(25);
    expect(screen.queryByText(/Load more|Loading/)).toBeNull();
});

test('the list refreshes by itself with every row that was loaded', async () => {
    const server = library(25);
    openApp('/dashboard');
    await screen.findByText('Showing 10 of 25');
    vi.useFakeTimers();
    screen.getByText('Load more').click();
    await passTime(0);
    const before = server.to('GET', '/documents').length;

    await passTime(15_000);

    expect(server.to('GET', '/documents')).toHaveLength(before + 1);
    expect(rows()).toBe(20);
});

test('a status shows only its documents', async () => {
    library(25);
    openApp('/dashboard');
    await screen.findByText('Showing 10 of 25');
    await user.click(screen.getByRole('button', { name: 'Failed', pressed: false }));
    await screen.findByText('Showing 5 of 5');
    expect(rows()).toBe(5);
});

test('a document is deleted only after you confirm', async () => {
    const server = library(3);
    openApp('/dashboard');
    await user.click(await screen.findByLabelText('Delete file-2.pdf'));
    let dialog = await screen.findByRole('dialog', { name: 'Delete document' });
    expect(dialog.textContent).toContain('file-2.pdf');
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(server.to('DELETE', '/documents/d2')).toHaveLength(0);

    await user.click(screen.getByLabelText('Delete file-2.pdf'));
    dialog = await screen.findByRole('dialog', { name: 'Delete document' });
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }));

    await screen.findByText('Showing 2 of 2');
    expect(server.to('DELETE', '/documents/d2')).toHaveLength(1);
    expect(screen.queryByLabelText('Delete file-2.pdf')).toBeNull();
    // The button that had the keyboard focus is gone.
    await waitFor(() =>
        expect(document.activeElement).toBe(
            screen.getByText('Your documents'),
        ),
    );
});

test('a delete that fails says why and keeps the document', async () => {
    library(3, { 'DELETE /documents/*': fail(503, 'The search index could not be updated.') });
    openApp('/dashboard');
    await user.click(await screen.findByLabelText('Delete file-2.pdf'));
    const dialog = await screen.findByRole('dialog', { name: 'Delete document' });
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }));

    await screen.findByText('The search index could not be updated.');
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(rows()).toBe(3);
});

test('a document opens from the list and can be deleted on its page', async () => {
    const server = library(3, {
        'GET /documents/*': { document_id: 'd2', filename: 'file-2.pdf', status: 'completed' },
        'GET /memory/*': { messages: [] },
    });
    openApp('/dashboard');
    await user.click(await screen.findByText('file-2.pdf'));
    await screen.findByLabelText('Ask a question about the document');
    expect(window.location.pathname).toBe('/documents/d2');

    await user.click(screen.getByText('Delete'));
    const dialog = await screen.findByRole('dialog', { name: 'Delete document' });
    expect(server.to('DELETE', '/documents/d2')).toHaveLength(0);
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }));

    await screen.findByText('Showing 2 of 2');
    expect(server.to('DELETE', '/documents/d2')).toHaveLength(1);
    expect(window.location.pathname).toBe('/dashboard');
});

test('the dashboard says what is missing when the server works only in part', async () => {
    serve({
        'GET /health': {
            status: 'degraded',
            components: {
                database: { status: 'ok' },
                vector_store: { status: 'ok', detail: 'backend=database, chunks=12' },
                reranking: { status: 'degraded', detail: 'Passages are not re-ranked: no model.' },
                ocr: { status: 'disabled', detail: 'Switched off (ENABLE_OCR=false)' },
            },
        },
    });
    openApp('/dashboard');

    await screen.findByText('Reduced capabilities');
    screen.getByText('Passages are not re-ranked: no model.');
    expect(screen.queryByText(/ENABLE_OCR|backend=/)).toBeNull();
});

test('while the server is down the dashboard claims no numbers', async () => {
    const down = fail(503, 'The server is restarting.');
    serve({ 'GET /documents': down, 'GET /health': down, 'GET /dashboard/metrics': down });
    openApp('/dashboard');

    await screen.findByText('The server is restarting.');
    expect(screen.queryByText(/^0( |%|$)/)).toBeNull();
    expect(screen.queryByRole('progressbar')).toBeNull();
});

test('an answer about one document comes from that one and says so', async () => {
    const source = { chunk_id: 'c1', page_number: 4, score: 0.62, content_preview: 'Ends in March.' };
    const replies = [true, false].map((embeddings_are_real) => ({
        message: 'On 4 March.',
        grounded: true,
        embeddings_are_real,
        sources: [source],
    }));
    const server = serve({
        'GET /documents/*': { document_id: 'd1', filename: 'lease.pdf', status: 'completed' },
        'GET /memory/*': { messages: [] },
        'POST /chat': () => replies.shift(),
    });
    openApp('/documents/d1');
    const box = await screen.findByLabelText('Ask a question about the document');
    // jsdom computes no heights.
    Object.defineProperty(screen.getByRole('log'), 'scrollHeight', { value: 700 });
    await user.type(box, 'When does it end?{Enter}');

    await screen.findByText('Written from this document. Check the cited pages.');
    expect(server.to('POST', '/chat')[0].body).toMatchObject({ document_id: 'd1' });
    screen.getByText('62% similar in meaning');
    screen.getByText(/^Matching words count too/);

    await user.type(box, 'And without a search model?{Enter}');
    await screen.findByText('Keyword-only search');
    expect(screen.getByRole('log').scrollTop).toBe(700);
    expect(screen.getAllByText('Sources (1)')).toHaveLength(2);
    expect(screen.getAllByText(/similar in meaning/)).toHaveLength(1);
});

test('a second Enter does not send the question again', async () => {
    const reply = later<object>();
    const server = serve({
        'GET /documents/*': { document_id: 'd1', filename: 'lease.pdf', status: 'completed' },
        'GET /memory/*': { messages: [] },
        'POST /chat': () => reply.answer,
    });
    openApp('/documents/d1');
    const box = await screen.findByLabelText('Ask a question about the document');
    await user.type(box, 'When does it end?{Enter}{Enter}');
    await user.type(box, 'And the rent?{Enter}');
    reply.send({ message: 'On 4 March.' });

    await screen.findByText('On 4 March.');
    expect(server.to('POST', '/chat')).toHaveLength(1);
});

test('another document starts without the answers and questions of the last one', async () => {
    const late = later<object>();
    const server = serve({
        'GET /documents/*': ({ path }: ApiRequest) => {
            const document_id = path.split('/').pop();
            return { document_id, filename: `${document_id}.pdf`, status: 'completed' };
        },
        'GET /memory/doc-d1': {
            messages: [
                { role: 'user', content: 'Who signed it?' },
                { role: 'assistant', content: 'Ann.' },
            ],
        },
        'GET /memory/doc-d2': { messages: [] },
        'POST /chat': ({ body }: ApiRequest) =>
            (body as { document_id: string }).document_id === 'd1'
                ? late.answer
                : { message: 'About d2.' },
    });
    openApp('/documents/d1');
    await screen.findByText('Ann.');
    const box = await screen.findByLabelText('Ask a question about the document');
    await user.type(box, 'When does it end?{Enter}');
    await user.type(box, 'A draft');

    goTo('/documents/d2');
    await screen.findByText('d2.pdf');
    const next = await screen.findByLabelText('Ask a question about the document');
    expect(next).toHaveProperty('value', '');
    // The answer still being written for the other document does not block this one.
    await user.type(next, 'What is this?{Enter}');
    expect(server.to('POST', '/chat')).toHaveLength(2);

    late.send({ message: 'On 4 March.' });
    await screen.findByText('About d2.');
    expect(screen.queryByText(/Ann\.|When does it end|On 4 March/)).toBeNull();
});

test('a document page says what is missing from the text and from earlier answers', async () => {
    serve({
        'GET /documents/*': {
            document_id: 'd1',
            filename: 'lease.pdf',
            status: 'completed',
            ocr_skipped_pages: [2],
            unreadable_characters: 3,
        },
        'GET /memory/*': {
            messages: [
                { role: 'user', content: 'When does it end?' },
                { role: 'assistant', content: 'On 4 March.' },
            ],
        },
    });
    openApp('/documents/d1');
    await screen.findByText('On 4 March.');
    screen.getByText(/^The sources and warnings of this answer were not kept/);
    screen.getByText(/Page 2 could not be read/);
    screen.getByText(/3 characters could not be read/);
});

test('a comparison that the server gives up on says why', async () => {
    const reason = 'These documents take too long to compare.';
    serve({
        'GET /documents': {
            documents: [{ document_id: 'd2', filename: 'old-lease.pdf', status: 'completed' }],
            total: 1,
        },
        'GET /documents/*': {
            document_id: 'd1',
            filename: 'lease.pdf',
            status: 'completed',
            extracted_text: 'Ends in March.',
        },
        'GET /memory/*': { messages: [] },
        'GET /documents/compare': fail(422, { error: 'ProcessingError', message: reason }),
    });
    openApp('/documents/d1');
    await screen.findByText('Compare with another document');
    fireEvent.mouseDown(await screen.findByRole('combobox'));
    await user.click(await screen.findByText('old-lease.pdf'));
    await user.click(screen.getByText('Compare'));

    await screen.findByText(reason);
    // The button works again.
    await screen.findByText('Compare');
});

test('a comparison leaves the screen with its document', async () => {
    serve({
        'GET /documents': {
            documents: [{ document_id: 'd2', filename: 'old-lease.pdf', status: 'completed' }],
            total: 1,
        },
        'GET /documents/*': ({ path }: ApiRequest) => {
            const document_id = path.split('/').pop();
            return { document_id, filename: `${document_id}.pdf`, status: 'completed' };
        },
        'GET /memory/*': { messages: [] },
        'GET /documents/compare': {
            left_document_id: 'd1',
            right_document_id: 'd2',
            changes: [{ kind: 'added', left: [], right: ['Pets are allowed.'] }],
            added: 1,
            removed: 0,
            changed: 0,
            truncated: false,
        },
    });
    openApp('/documents/d1');
    await screen.findByText('Compare with another document');
    fireEvent.mouseDown(await screen.findByRole('combobox'));
    await user.click(await screen.findByText('old-lease.pdf'));
    await user.click(screen.getByText('Compare'));
    await screen.findByText(/Pets are allowed/);

    goTo('/documents/d3');
    await screen.findByText('d3.pdf');
    expect(screen.queryByText(/Pets are allowed/)).toBeNull();
});
